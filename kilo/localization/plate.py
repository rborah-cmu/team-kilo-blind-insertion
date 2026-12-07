"""Four-contact plate localization shared by simulation and hardware (no box-size prior)."""

import numpy as np

from kilo.config import load_config
from kilo.localization.fit import fit_box


def localize_plate_with_size(waypoints, probe, travel):
    """Sweep, sample all four faces, and jointly fit box center, yaw, and half-sizes."""
    for point in waypoints[1:]:
        hit = probe(point)
        if hit is not None:
            break
    else:
        raise RuntimeError("Sweep ended without touching the plate")

    def touch_from(origin, outward):
        _, target = travel(np.array([origin, outward]))
        print("Crossing from", origin, "toward", target, flush=True)
        contact = probe(target)
        if contact is None:
            raise RuntimeError("Crossing ended without touching the plate")
        print("Contact:", contact, flush=True)
        return contact

    first, force = hit
    print("First contact:", hit, flush=True)
    normal = force / np.linalg.norm(force)
    opposite, opposite_force = touch_from(first, -normal)
    midpoint = (first + opposite) / 2
    tangent = np.array([-normal[1], normal[0]])
    left, left_force = touch_from(midpoint, tangent)
    right, right_force = touch_from(midpoint, -tangent)

    contacts = [(first, force), (opposite, opposite_force), (left, left_force), (right, right_force)]
    # Take a 5th contact offset 25% toward `first` along the first-opposite chord so two contacts
    # land on the same face, geometrically locking yaw without relying on frictional forces or box size.
    offset_origin = midpoint + 0.25 * (first - midpoint)
    try:
        extra, extra_force = touch_from(offset_origin, tangent)
        contacts.append((extra, extra_force))
    except RuntimeError:
        pass

    # Only the gripped peg shaft radius is known; box dimensions are estimated from contacts.
    cfg = load_config()
    radius = float(cfg["peg"]["shaft_radius"])
    samples = np.array([c[0] for c in contacts], dtype=float)
    forces = np.array([c[1] for c in contacts], dtype=float)
    fit = fit_box(samples, forces, half_sizes=None, radius=radius)
    return fit.center, fit.yaw_deg, fit.half_sizes


def localize_plate(waypoints, probe, travel):
    """Sweep, sample the other faces, and fit the plate pose without knowing box size."""
    center, yaw_deg, _ = localize_plate_with_size(waypoints, probe, travel)
    return center, yaw_deg
