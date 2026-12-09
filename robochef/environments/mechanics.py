"""Kitchen appliance mechanics: environment logic, not learned behaviour.

Everything here reacts to what the robot physically does (a button travelling
down, a container standing in a region, a tilted jar, a blade hitting the
carrot) and updates simple state machines. None of it moves the robot.

    Coffee machine  power button toggles on/off. When on, pressing brew (or milk)
                    with a container standing at the outlet dispenses coffee
                    (or milk) for `brew_steps`. Removing the container while
                    dispensing aborts it. Lights: power (red), dispensing
                    (amber), done (green).
    Ice dispenser   a container standing under the chute for `ice_steps` gets ice.
    Blender         pressing its button with the jar seated (lid on, not empty)
                    blends for `blend_steps`; the jar's contents become blended.
    Pouring         a container tilted past `pour_tilt_deg` empties into another
                    container if its mouth is over it, otherwise the contents spill.
    Chopping        a blade hit counts as a chop when the knife is held, the blade is
                    upright and across the carrot, the edge moves down fast enough
                    and is at an uncut segment boundary; the carrot segments then
                    slide apart there. The blade must be lifted again before the
                    next chop.
"""

from __future__ import annotations

import mujoco
import numpy as np

CONTAINERS = ("coffee_cup", "drinking_glass", "blender_jar")
# Height of each container's rim above its base (for pouring checks).
RIM_HEIGHT = {"coffee_cup": 0.09, "drinking_glass": 0.11, "blender_jar": 0.13}
MOUTH_SITE = {"coffee_cup": None, "drinking_glass": None, "blender_jar": "jar_mouth"}
FILL_GEOM = {"coffee_cup": "coffee_cup_fill", "drinking_glass": "drinking_glass_fill",
             "blender_jar": "blender_jar_fill"}
BUTTON_JOINTS = {"power": "cm_power_button_joint", "brew": "cm_brew_button_joint",
                 "milk": "cm_milk_button_joint", "blender": "blender_button_joint"}
BUTTON_SITES = {"power": "power_button_top", "brew": "brew_button_top",
                "milk": "milk_button_top", "blender": "blender_button_top"}
BUTTON_BODIES = {"power": "cm_power_button", "brew": "cm_brew_button",
                 "milk": "cm_milk_button", "blender": "blender_button"}
CARROT_SEGMENTS = tuple(f"carrot_seg{i}" for i in range(6))
SEGMENT_LENGTH = 0.02

LIGHTS = {  # geom: (off rgba, on rgba)
    "cm_power_light": ((0.25, 0.05, 0.05, 1), (1.0, 0.15, 0.15, 1)),
    "cm_brew_light": ((0.25, 0.18, 0.03, 1), (1.0, 0.70, 0.10, 1)),
    "cm_done_light": ((0.05, 0.25, 0.05, 1), (0.20, 1.00, 0.30, 1)),
    "blender_light": ((0.05, 0.05, 0.25, 1), (0.30, 0.50, 1.00, 1)),
}


def fill_colour(contents: dict) -> tuple:
    """Display colour for a container's contents (alpha 0 = empty)."""
    ing = contents["ingredients"]
    if not ing:
        return (0.35, 0.2, 0.1, 0.0)
    if contents["blended"]:
        return (0.82, 0.68, 0.52, 1.0)          # frappe
    if ing == {"ice"}:
        return (0.85, 0.93, 1.0, 0.8)
    if ing == {"milk"}:
        return (0.96, 0.96, 0.92, 1.0)
    if "coffee" in ing and "milk" in ing:
        return (0.70, 0.52, 0.35, 1.0)
    if "coffee" in ing and "ice" in ing:
        return (0.42, 0.27, 0.16, 0.95)         # iced coffee
    if "coffee" in ing:
        return (0.30, 0.17, 0.08, 1.0)
    return (0.8, 0.8, 0.8, 1.0)


def drink_name(contents: dict) -> str:
    ing = contents["ingredients"]
    if not ing:
        return "empty"
    if contents["blended"] and ing == {"coffee", "milk", "ice"}:
        return "frappe"
    if ing == {"coffee"}:
        return "black coffee"
    if ing == {"coffee", "ice"}:
        return "iced coffee"
    return " + ".join(sorted(ing)) + (" (blended)" if contents["blended"] else "")


class KitchenMechanics:
    def __init__(self, env):
        self.env = env
        m = env.model
        self.cfg = env.config["mechanics"]
        self.chop_cfg = self.cfg["chop"]
        self.dt = env.frame_skip * m.opt.timestep
        self.body_id = {n: m.body(n).id for n in (*CONTAINERS, "blender_lid", "knife", "carrot",
                                                     "left_finger", "right_finger")}
        self.button_qadr = {b: m.jnt_qposadr[m.joint(j).id] for b, j in BUTTON_JOINTS.items()}
        self.free_qadr = {n: m.jnt_qposadr[m.joint(f"{n}_free").id]
                          for n in (*CONTAINERS, "blender_lid", "knife")}
        self.free_dadr = {n: m.jnt_dofadr[m.joint(f"{n}_free").id]
                          for n in (*CONTAINERS, "blender_lid", "knife")}
        self.fill_gid = {c: m.geom(g).id for c, g in FILL_GEOM.items()}
        self.light_gid = {g: m.geom(g).id for g in LIGHTS}
        self.seg_gid = [m.geom(g).id for g in CARROT_SEGMENTS]
        self.seg_pos0 = m.geom_pos[self.seg_gid].copy()
        self.blade_gid = m.geom("knife_blade").id
        self.board_body = m.body("cutting_board").id
        self.welded = [tuple(p) for p in env.config.get("welds", [])]
        self.stations: dict[str, np.ndarray] = {}
        self._weld_offsets: dict[str, np.ndarray] = {}
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self) -> None:
        env = self.env
        self.contents = {c: {"ingredients": set(), "blended": False} for c in CONTAINERS}
        self.machine_on = False
        self.machine_state = "idle"      # idle | dispensing | done
        self.dispense_kind = None
        self.dispense_target = None
        self.dispense_timer = 0
        self.ice_timer = {c: 0 for c in CONTAINERS}
        self.blender_state = "idle"      # idle | blending | done
        self.blend_timer = 0
        self.pour_progress = 0
        self.cuts: set[int] = set()
        self.chop_armed = True
        self.chops_rejected = 0
        self._prev_edge = env.site_pos("knife_edge")
        self._prev_pressed = {b: False for b in BUTTON_JOINTS}
        self.events: list[str] = []
        self.new_presses: list[str] = []
        self.chopped_this_step = False
        self.env.model.geom_pos[self.seg_gid] = self.seg_pos0
        # Station surface points (static, but body_start stations use the reset pose).
        for name, spec in env.config["stations"].items():
            if "site" in spec:
                self.stations[name] = env.site_pos(spec["site"])
            else:
                self.stations[name] = env.body_pos(spec["body_start"])
        for a, b in self.welded:
            self._weld_offsets[b] = env.body_pos(b) - env.body_pos(a)
        self._update_visuals()

    def reset_tracking(self) -> None:
        """Re-read edge-detection state after objects were moved during episode set-up."""
        self._prev_edge = self.env.site_pos("knife_edge")
        self._prev_pressed = {b: self.is_pressed(b) for b in BUTTON_JOINTS}
        self.events = []
        self.new_presses = []
        self._update_visuals()

    def snapshot(self) -> dict:
        return {
            "machine_on": self.machine_on, "machine_state": self.machine_state,
            "blender_state": self.blender_state, "chops": len(self.cuts),
            "contents": {c: drink_name(v) for c, v in self.contents.items()},
        }

    # ---------------------------------------------------------- queries
    def button_travel(self, button: str) -> float:
        return float(self.env.data.qpos[self.button_qadr[button]])

    def is_pressed(self, button: str) -> bool:
        return self.button_travel(button) < self.cfg["press_threshold"]

    def upright(self, body: str) -> float:
        return float(self.env.data.xmat[self.body_id[body]].reshape(3, 3)[2, 2])

    def container_at(self, station: str) -> str | None:
        """Container standing upright at `station`, if any."""
        target = self.stations[station]
        for c in CONTAINERS:
            p = self.env.data.xpos[self.body_id[c]]
            if (np.linalg.norm(p[:2] - target[:2]) < self.cfg["station_radius"]
                    and abs(p[2] - target[2]) < self.cfg["station_height_tol"]
                    and self.upright(c) > 0.9):
                return c
        return None

    def knife_held(self) -> bool:
        env = self.env
        knife = {self.body_id["knife"]}
        return (env.contact_force({self.body_id["left_finger"]}, knife) > 0.3
                and env.contact_force({self.body_id["right_finger"]}, knife) > 0.3)

    def carrot_boundaries(self) -> np.ndarray:
        """World positions of the 5 segment boundaries (top of the carrot)."""
        d = self.env.data
        pos = d.xpos[self.body_id["carrot"]]
        rot = d.xmat[self.body_id["carrot"]].reshape(3, 3)
        local = [np.array([0.0, (i - 2) * SEGMENT_LENGTH, 0.032]) for i in range(5)]
        return np.array([pos + rot @ p for p in local])

    def carrot_axis(self) -> np.ndarray:
        return self.env.data.xmat[self.body_id["carrot"]].reshape(3, 3)[:, 1].copy()

    # ---------------------------------------------------------- actions
    def place_container(self, name: str, xyz) -> None:
        """Teleport a container (and anything welded to it) upright to a base position.
        Only used when setting up a training episode."""
        d = self.env.data
        xyz = np.asarray(xyz, dtype=float) + np.array([0, 0, 0.0005])
        for body, pos in [(name, xyz)] + [(b, xyz + self._weld_offsets[b])
                                         for a, b in self.welded if a == name]:
            q = self.free_qadr[body]
            d.qpos[q:q + 3] = pos
            d.qpos[q + 3:q + 7] = [1, 0, 0, 0]
            dof = self.free_dadr[body]
            d.qvel[dof:dof + 6] = 0.0
        mujoco.mj_forward(self.env.model, d)

    def set_contents(self, container: str, ingredients, blended: bool = False) -> None:
        self.contents[container] = {"ingredients": set(ingredients), "blended": blended}
        self._update_visuals()

    # ----------------------------------------------------------- update
    def update(self) -> None:
        """Advance every appliance by one control step."""
        self.events = []
        self.new_presses = []
        for b in BUTTON_JOINTS:
            pressed = self.is_pressed(b)
            if pressed and not self._prev_pressed[b]:
                self.new_presses.append(b)
            self._prev_pressed[b] = pressed
        self._update_coffee_machine()
        self._update_ice()
        self._update_blender()
        self._update_pouring()
        self._update_chopping()
        self._update_visuals()

    def _update_coffee_machine(self) -> None:
        cfg = self.cfg
        if "power" in self.new_presses:
            self.machine_on = not self.machine_on
            self.events.append("machine_on" if self.machine_on else "machine_off")
            if not self.machine_on:
                if self.machine_state == "dispensing":
                    self.events.append("dispense_aborted")
                self.machine_state = "idle"
        for kind, button in (("coffee", "brew"), ("milk", "milk")):
            if button in self.new_presses and self.machine_on and self.machine_state != "dispensing":
                container = self.container_at("coffee_outlet")
                if container is None:
                    self.events.append(f"{kind}_no_container")
                else:
                    self.machine_state = "dispensing"
                    self.dispense_kind, self.dispense_target = kind, container
                    self.dispense_timer = int(cfg["brew_steps"])
                    self.events.append(f"{kind}_started")
        if self.machine_state == "dispensing":
            if self.container_at("coffee_outlet") != self.dispense_target:
                self.machine_state = "idle"
                self.events.append("dispense_aborted")
            else:
                self.dispense_timer -= 1
                if self.dispense_timer <= 0:
                    self.contents[self.dispense_target]["ingredients"].add(self.dispense_kind)
                    self.machine_state = "done"
                    self.events.append(f"{self.dispense_kind}_done")
        elif self.machine_state == "done" and self.container_at("coffee_outlet") != self.dispense_target:
            self.machine_state = "idle"

    def _update_ice(self) -> None:
        here = self.container_at("ice_dispenser")
        for c in CONTAINERS:
            if c == here:
                self.ice_timer[c] += 1
                if self.ice_timer[c] == int(self.cfg["ice_steps"]):
                    self.contents[c]["ingredients"].add("ice")
                    self.events.append(f"ice_added_{c}")
            else:
                self.ice_timer[c] = 0

    def _lid_on(self) -> bool:
        jar, lid = self.env.data.xpos[self.body_id["blender_jar"]], self.env.data.xpos[self.body_id["blender_lid"]]
        return bool(np.linalg.norm(lid[:2] - jar[:2]) < 0.01 and 0.11 < lid[2] - jar[2] < 0.13)

    def _update_blender(self) -> None:
        seated = self.container_at("blender_seat") == "blender_jar"
        if "blender" in self.new_presses and self.blender_state != "blending":
            if not seated:
                self.events.append("blender_no_jar")
            elif not self._lid_on():
                self.events.append("blender_no_lid")
            elif not self.contents["blender_jar"]["ingredients"]:
                self.events.append("blender_empty")
            else:
                self.blender_state = "blending"
                self.blend_timer = int(self.cfg["blend_steps"])
                self.events.append("blend_started")
        if self.blender_state == "blending":
            if not seated:
                self.blender_state = "idle"
                self.events.append("blend_aborted")
            else:
                self.blend_timer -= 1
                if self.blend_timer <= 0:
                    self.contents["blender_jar"]["blended"] = True
                    self.blender_state = "done"
                    self.events.append("blend_done")
        elif self.blender_state == "done" and not seated:
            self.blender_state = "idle"

    def _mouth(self, c: str) -> np.ndarray:
        if MOUTH_SITE[c]:
            return self.env.site_pos(MOUTH_SITE[c])
        rot = self.env.data.xmat[self.body_id[c]].reshape(3, 3)
        return self.env.data.xpos[self.body_id[c]] + rot @ np.array([0, 0, RIM_HEIGHT[c]])

    def _update_pouring(self) -> None:
        cos_pour = np.cos(np.deg2rad(self.cfg["pour_tilt_deg"]))
        pouring_now = False
        for c in CONTAINERS:
            if not self.contents[c]["ingredients"] or self.upright(c) > cos_pour:
                continue
            mouth = self._mouth(c)
            target = None
            for other in CONTAINERS:
                if other == c or self.upright(other) < 0.9:
                    continue
                base = self.env.data.xpos[self.body_id[other]]
                rim = base[2] + RIM_HEIGHT[other]
                if (np.linalg.norm(mouth[:2] - base[:2]) < self.cfg["pour_radius"]
                        and rim - 0.01 < mouth[2] < rim + 0.15):
                    target = other
            if target is None:
                self.contents[c] = {"ingredients": set(), "blended": False}
                self.pour_progress = 0
                self.events.append(f"spilled_{c}")
                continue
            pouring_now = True
            self.pour_progress += 1
            if self.pour_progress >= int(self.cfg["pour_steps"]):
                src, dst = self.contents[c], self.contents[target]
                dst["ingredients"] |= src["ingredients"]
                dst["blended"] = dst["blended"] or src["blended"]
                self.contents[c] = {"ingredients": set(), "blended": False}
                self.pour_progress = 0
                self.events.append(f"poured_{c}_into_{target}")
        if not pouring_now:
            self.pour_progress = 0

    def _update_chopping(self) -> None:
        cfg, env = self.chop_cfg, self.env
        self.chopped_this_step = False
        edge = env.site_pos("knife_edge")
        down_speed = (self._prev_edge[2] - edge[2]) / self.dt
        self._prev_edge = edge
        carrot_top = self.carrot_boundaries()[0][2]
        if not self.chop_armed and edge[2] > carrot_top + cfg["rearm_height"]:
            self.chop_armed = True
        if len(self.cuts) >= 5 or not self._blade_hits_carrot():
            return
        rot = env.data.xmat[self.body_id["knife"]].reshape(3, 3)
        blade_dir, blade_up = rot[:, 0], rot[:, 2]
        axis = self.carrot_axis()
        upright_ok = blade_up[2] > np.cos(np.deg2rad(cfg["max_blade_tilt_deg"]))
        across_ok = abs(blade_dir @ axis) < np.sin(np.deg2rad(cfg["max_cross_angle_deg"]))
        along = (edge - env.data.xpos[self.body_id["carrot"]]) @ axis
        boundary = int(np.argmin([abs(along - (i - 2) * SEGMENT_LENGTH) for i in range(5)]))
        at_boundary = abs(along - (boundary - 2) * SEGMENT_LENGTH) < cfg["boundary_tol"]
        valid = (self.chop_armed and upright_ok and across_ok and at_boundary
                 and boundary not in self.cuts and down_speed > cfg["min_down_speed"]
                 and self.knife_held())
        if valid:
            self.cuts.add(boundary)
            self.chop_armed = False
            self.chopped_this_step = True
            self.events.append(f"chop_{boundary}")
            self._split_carrot()
        elif self.chop_armed:
            self.chops_rejected += 1

    def _blade_hits_carrot(self) -> bool:
        m, d = self.env.model, self.env.data
        segs = set(self.seg_gid)
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == self.blade_gid and c.geom2 in segs) or (c.geom2 == self.blade_gid and c.geom1 in segs):
                return True
        return False

    def _split_carrot(self) -> None:
        """Slide segments apart at every cut (visual only; segments stay static)."""
        sep = self.chop_cfg["separation"]
        n = len(self.cuts)
        for i, gid in enumerate(self.seg_gid):
            cuts_before = sum(1 for b in self.cuts if b < i)   # boundary b lies between seg b and b+1
            offset = sep * (cuts_before - n / 2)
            self.env.model.geom_pos[gid] = self.seg_pos0[i] + np.array([0, offset, 0])

    def _update_visuals(self) -> None:
        m = self.env.model
        for c, gid in self.fill_gid.items():
            m.geom_rgba[gid] = fill_colour(self.contents[c])
        state = {
            "cm_power_light": self.machine_on,
            "cm_brew_light": self.machine_state == "dispensing",
            "cm_done_light": self.machine_state == "done",
            "blender_light": self.blender_state == "blending",
        }
        for g, on in state.items():
            m.geom_rgba[self.light_gid[g]] = LIGHTS[g][1 if on else 0]
