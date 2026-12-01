# Copyright 2021 Google LLC; local boundary helper copyright project contributors.
# Licensed under the Apache License, Version2.0 (the License).
# You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed in writing, software is distributed AS IS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND. See the License for limitations.
"""Upstream-based closedwall zero-normal-flux capability port; not vendor patch.

Interior advect_van_leer source is byte-identical modulo function/helper names.
Only closed constant Dirichlet velocity/scalar boundaries are supported here.
Tangential lid values are retained in original arrays/BC for reconstruction.
"""
import math
import jax.numpy as jnp
from jax_cfd.base import grids,boundaries,interpolation
from jax_cfd.base import finite_differences as fd
GridVariable=grids.GridVariable
GridArray=grids.GridArray
GridVariableVector=tuple[GridVariable,...]
UPSTREAM_ADVECTION_FILE_SHA256='25fc2f8842c17c47bd7d20a902efbdeaab84da2cd067e0b15cffc1aa64661ca4'
UPSTREAM_FUNCTION_SHA256='acf05f0b9bd42d952353e6d3f0821d9721cbbf7185503e0e2f860f4f4f466dcc'

def closed_zero_normal_flux_bc(u,c,flux_direction):
    """F_n=(v·n)c=0; transverse flux ghosts only feed directional divergence.

    u is velocity component in flux_direction. Nonzero tangential lid speed
    does not imply penetration. This helper does not replace true state BC.
    """
    if u.grid!=c.grid or u.grid.ndim!=2 or flux_direction not in (0,1):
        raise ValueError('matched2D closed grid and explicit fluxdirection required')
    for bc in (u.bc,c.bc):
        if not isinstance(bc,boundaries.ConstantBoundaryConditions):
            raise ValueError('only constant Dirichlet BC supported')
        if any(tuple(types)!=(boundaries.BCType.DIRICHLET,)*2 for types in bc.types):
            raise ValueError('closed Dirichlet walls only, no open/periodic fallback')
        if any(not math.isfinite(float(value)) for side in bc.bc_values for value in side):
            raise ValueError('finite fixed boundary values required')
    if any(float(v)!=0. for v in u.bc.bc_values[flux_direction]):
        raise ValueError('nonzero normal velocity is outside zero-flux contract')
    return boundaries.ConstantBoundaryConditions(
        ((boundaries.BCType.DIRICHLET,boundaries.BCType.DIRICHLET),)*2,
        ((0.,0.),)*2)

def closed_advect_van_leer(
    c: GridVariable,
    v: GridVariableVector,
    dt: float,
    mode: str = boundaries.Padding.MIRROR,
) -> GridArray:
  """Computes advection of a scalar quantity `c` by the velocity field `v`.

  Implements Van-Leer flux limiting scheme that uses second order accurate
  approximation of fluxes for smooth regions of the solution. This scheme is
  total variation diminishing (TVD). For regions with high gradients flux
  limitor transformes the scheme into a first order method. For [1] for
  reference. This function follows the following procedure:

    1. Shifts c to offset < 1 if necessary.
    2. Scalar c now has a well defined right-hand (upwind) value.
    3. Computes upwind flux for each direction.
    4. Computes van leer flux limiter:
      a. Use the shifted c to interpolate each component of `v` to the
        right-hand (upwind) face of the control volume centered on  `c`.
      b. Compute the ratio of successive gradients:
        In nonperiodic case, the value outside the boundary is not defined.
        Mode is used to interpolate past the boundary.
      c. Compute flux limiter function.
      d. Computes higher order flux correction.
    5. Combines fluxes and assigns flux boundary condition.
    6. Computes the negative divergence of fluxes.
    7. Shifts the computed values back to original offset of c.

  Args:
    c: the quantity to be transported.
    v: a velocity field. Should be defined on the same Grid as c.
    dt: time step for which this scheme is TVD and second order accurate
      in time.
    mode: For non-periodic BC, specifies extrapolation of values beyond the
      boundary, which is used by nonlinear interpolation.

  Returns:
    The time derivative of `c` due to advection by `v`.

  #### References

  [1]:  MIT 18.336 spring 2009 Finite Volume Methods Lecture 19.
        go/mit-18.336-finite_volume_methods-19
  [2]:
    www.ita.uni-heidelberg.de/~dullemond/lectures/num_fluid_2012/Chapter_4.pdf

  """
  # TODO(dkochkov) reimplement this using apply_limiter method.
  c_left_var = c
  # if the offset is 1., shift by 1 to offset 0.
  # otherwise c_right is not defined.
  for ax in range(c.grid.ndim):
    # int(c.offset[ax] % 1 - c.offset[ax]) = -1 if c.offset[ax] is 1 else
    # int(c.offset[ax] % 1 - c.offset[ax]) = 0.
    # i.e. this shifts the 1 aligned data to 0 offset, the rest is unchanged.
    c_left_var = c.bc.impose_bc(
        c_left_var.shift(int(c.offset[ax] % 1 - c.offset[ax]), axis=ax))
  offsets = grids.control_volume_offsets(c_left_var)
  # if c offset is 0, aligned_v is at 0.5.
  # if c offset is at .5, aligned_v is at 1.
  aligned_v = tuple(interpolation.linear(u, offset)
                    for u, offset in zip(v, offsets))
  flux = []
  # Assign flux boundary condition
  flux_bc = [
      closed_zero_normal_flux_bc(u, c, direction)
      for direction, u in enumerate(v)
  ]
  # first, compute upwind flux.
  for axis, u in enumerate(aligned_v):
    c_center = c_left_var.data
    # by shifting c_left + 1, c_right is well-defined.
    c_right = c_left_var.shift(+1, axis=axis).data
    upwind_flux = grids.applied(jnp.where)(
        u.array > 0, u.array * c_center, u.array * c_right)
    flux.append(upwind_flux)
  # next, compute van_leer correction.
  for axis, (u, h) in enumerate(zip(aligned_v, c.grid.step)):
    u = u.bc.shift(u.array, int(u.offset[axis] % 1 - u.offset[axis]), axis=axis)
    # c is put to offset .5 or 1.
    c_center_arr = c.shift(int(1 - c.offset[ax]), axis=ax)
    # if c offset is 1, u offset is .5.
    # if c offset is .5, u offset is 0.
    # u_i is always on the left of c_center_var_i
    c_center = c_center_arr.data
    # shift -1 are well defined now
    # shift +1 is not well defined for c offset 1 because then c(wall + 1) is
    # not defined.
    # However, the flux that uses c(wall + 1) offset gets overridden anyways
    # when flux boundary condition is overridden.
    # Thus, any mode can be used here.
    c_right = c.bc.shift(c_center_arr, +1, axis=axis, mode=mode).data
    c_left = c.bc.shift(c_center_arr, -1, axis=axis).data
    # shift -2 is tricky:
    # It is well defined if c is periodic.
    # Else, c(-1) or c(-1.5) are not defined.
    # Then, mode is used to interpolate the values.
    c_left_left = c.bc.shift(
        c_center_arr, -2, axis, mode=mode).data

    numerator_positive = c_left - c_left_left
    numerator_negative = c_right - c_center
    numerator = grids.applied(jnp.where)(u > 0, numerator_positive,
                                         numerator_negative)
    denominator = grids.GridArray(c_center - c_left, u.offset, u.grid)
    # We want to calculate denominator / (abs(denominator) + abs(numerator))
    # To make it differentiable, it needs to be done in stages.

    # ensures that there is no division by 0
    phi_van_leer_denominator_avoid_nans = grids.applied(jnp.where)(
        abs(denominator) > 0, (abs(denominator) + abs(numerator)), 1.)

    phi_van_leer_denominator_inv = denominator / phi_van_leer_denominator_avoid_nans

    phi_van_leer = numerator * (grids.applied(jnp.sign)(denominator) +
                                grids.applied(jnp.sign)
                                (numerator)) * phi_van_leer_denominator_inv
    abs_velocity = abs(u)
    courant_numbers = (dt / h) * abs_velocity
    pre_factor = 0.5 * (1 - courant_numbers) * abs_velocity
    flux_correction = pre_factor * phi_van_leer
    # Shift back onto original offset.
    flux_correction = flux_bc[axis].shift(
        flux_correction, int(offsets[axis][axis] - u.offset[axis]), axis=axis)
    flux[axis] += flux_correction
  flux = tuple(flux_bc[axis].impose_bc(f) for axis, f in enumerate(flux))
  advection = -fd.divergence(flux)
  # shift the variable back onto the original offset
  for ax in range(c.grid.ndim):
    advection = c.bc.shift(
        advection, -int(c.offset[ax] % 1 - c.offset[ax]), axis=ax)
  return advection



def closed_compatible_pressure_solve(v,q0=None,pressure_bc=None):
    """Poisson RHS uses prescribed normal-face values BEFORE projection.

    Outer upstream projection still imposes true velocityBC after subtraction.
    Homogeneous pressure-normal gradient makes its result equal P(BC(qstar)).
    No velocityBC data, interior scheme or upstream implementation is mutated.
    """
    from jax_cfd.base import pressure
    for direction,u in enumerate(v):
        closed_zero_normal_flux_bc(u,u,direction)
    prescribed=tuple(u.bc.impose_bc(u.array) for u in v)
    return pressure.solve_fast_diag(prescribed,q0,pressure_bc)
