"""Refine the hole estimate using measured vertical presses."""

import numpy as np

from kilo.localization.archive.hole_filter import HoleSearchFilter


def localize_hole(center, yaw_deg, nominal_top, cfg, press, run, *, rng=None, on_update=None,
                  half_sizes=None, use_cad_offset: bool = False):
    """Update the run with the measured presses and return the final particle filter.

    The press callback returns the measured 3D tip position and whether contact
    stopped the descent. The run record is updated after each measurement.
    ``on_update(belief, run)``, if given, is called after each measurement (live view).
    ``half_sizes`` is the estimated (hx, hy) from plate localization so no hardcoded box size is used.
    """

    def notify(belief):
        if on_update is not None:
            try:
                on_update(belief, run)
            except Exception:
                pass  # visualization must never affect the search
    settings = cfg["hole_search"]
    depth = settings["drop_depth"]
    # At full chamfer engagement, only the shaft-to-bore clearance permits a drop.
    capture = cfg["hole"]["radius"] - cfg["peg"]["shaft_radius"]
    radius = cfg["hole"]["max_offset_from_center"]
    rng = np.random.default_rng(rng)
    belief = HoleSearchFilter(center, radius, capture, settings["num_particles"], rng=rng)
    yaw = np.radians(yaw_deg)
    axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

    # Take the surface reference outside the hole search disc using the estimated box half-length.
    ref_offset = float(half_sizes[1]) * 0.5 if half_sizes is not None else max(radius + 0.015, 0.03)
    ref_xy = np.asarray(center, float) + ref_offset * axes[:, 1]
    # The extra millimetre leaves room for the joint-space IK positioning error.
    margin = .001
    tip, contact = press(ref_xy, nominal_top - depth - margin, "descent-reference")
    run.update(status="no_surface_reference", capture_radius_m=capture, drop_depth_m=depth,
               presses=[], reference={"tip": tip.tolist(), "contact": bool(contact)})
    notify(belief)
    if not contact:
        return belief
    surface_z = tip[2]
    run["surface_z_m"] = float(surface_z)
    run["status"] = "in_progress"

    # Without privileged CAD offset, probe the estimated center first and let the particle filter guide search.
    if use_cad_offset:
        cad_offset = axes @ cfg["hole"]["cad_offset"]
        initial_candidates = [np.asarray(center, float) + cad_offset, np.asarray(center, float) - cad_offset]
    else:
        initial_candidates = [np.asarray(center, float)]
    tried = []
    confirmed = False
    for i in range(settings["max_presses"]):
        point = initial_candidates[i] if i < len(initial_candidates) and not confirmed else belief.next_press(
            exclude=tried)
        if point is None:
            break
        tip, contact = press(point, surface_z - depth - margin, f"descent-hole-{i + 1}")
        progressed = float(surface_z - tip[2])
        dropped = progressed >= depth
        run["presses"].append(dict(target_xy=point.tolist(), tip=tip.tolist(), contact=bool(contact),
                                   depth_m=progressed, dropped=dropped))
        if not dropped and not contact:
            # No contact and inadequate measured depth is an incomplete press.
            run["status"] = "incomplete_press"
            return belief
        tried.extend((point, tip[:2]))
        if dropped and not confirmed:
            # The broad prior can have fewer than one particle inside the
            # submillimetre capture disc. Reinitialise within the measured hit.
            belief = HoleSearchFilter(tip[:2], capture, capture, settings["num_particles"], rng=rng)
            confirmed = True
        belief.update_press(tip[:2], dropped)
        mean, covariance = belief.estimate()
        std = float(np.sqrt(np.linalg.eigvalsh(covariance)[-1]))
        run.update(center=mean.tolist(), covariance=covariance.tolist(), std_m=std)
        notify(belief)
        print(f"Hole press {i + 1}: {'drop' if dropped else 'surface'}, {progressed * 1000:.1f} mm", flush=True)
        if confirmed and std <= settings["stop_std"]:
            run["status"] = "found"
            return belief
    run["status"] = "unconfirmed"
    return belief
