# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg, SceneEntityCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

from quadruped_robot.terrains.terrain_generator_cfg import EARTHQUAKE_TERRAINS_CFG

from ... import mdp


@configclass
class LocomotionSceneCfg(InteractiveSceneCfg):
    """Cấu hình cảnh mô phỏng: địa hình động đất, robot, cảm biến và ánh sáng."""

    # 1. Địa hình đống đổ nát & khe nứt động đất kèm đặc trưng đàn hồi nền đất
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=EARTHQUAKE_TERRAINS_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",  # Nhân hệ số ma sát giữa bàn chân và mặt đất
            restitution_combine_mode="max",  # Biến dạng đàn hồi lớn nhất
            static_friction=0.8,  # Hệ số ma sát tĩnh
            dynamic_friction=0.7,  # Hệ số ma sát động
            restitution=0.0,  # Hệ số đàn hồi
            # Độ cứng & giảm chấn tiếp xúc mô phỏng lớp vữa/gạch vụn lún nhẹ
            compliant_contact_stiffness=4.0e4,
            compliant_contact_damping=2.0e3,
        ),
        debug_vis=False,
    )

    # 2. Mô hình robot (được gán cụ thể ở lớp cấu hình robot con)
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 3. Cảm biến lực tiếp xúc (bật history_length=2 để đo Impact Rate & track_air_time cho Gait Duty Factor)
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=2,
        track_air_time=True,
    )

    # 4. Cảm biến IMU gắn trên thân chính (đo góc nghiêng và độ giật chấn động IMU Linear Jerk)
    imu_base = ImuCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        update_period=0.0,
    )

    # 5. Ánh sáng môi trường
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class ActionsCfg:
    """Điều khiển góc vị trí mục tiêu cho 12 khớp của Unitree Go2."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Define observation groups and terms."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Policy observation terms."""

        observation = ObsTerm(func=mdp.observation)

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Cấu hình sự kiện khởi tạo và ngẫu nhiên hóa vật lý (Domain Randomization)."""

    reset = EventTerm(func=mdp.reset, mode="reset")

    # Ngẫu nhiên hóa ma sát bàn chân - mặt đất (bê tông thô -> gạch phủ bụi trơn)
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot"),
            "static_friction_range": (0.35, 1.15),
            "dynamic_friction_range": (0.30, 1.00),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )

    # Xung lực nhiễu ngẫu nhiên mô phỏng gạch vụn sụt/trượt dưới chân
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )


@configclass
class RewardsCfg:
    """Define task reward terms and weights."""

    reward = RewTerm(func=mdp.reward, weight=1.0)


@configclass
class TerminationsCfg:
    """Define termination and timeout terms."""

    termination = DoneTerm(func=mdp.termination)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    """Cấu hình học tăng tiến độ khó địa hình."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):
    """Configure the manager-based task."""

    sim: SimulationCfg = SimulationCfg()
    scene: LocomotionSceneCfg = LocomotionSceneCfg(num_envs=1, env_spacing=4.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        """Thiết lập chu kỳ mô phỏng, vật lý và đồng bộ vật liệu tiếp xúc."""
        # Tần số vật lý 200 Hz (dt=0.005s), tần số điều khiển policy 50 Hz (decimation=4)
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
