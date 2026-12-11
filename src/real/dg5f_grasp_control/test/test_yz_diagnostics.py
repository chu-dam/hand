from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.ros_debug import build_yz_hold_diagnostics_data


@pytest.mark.parametrize("direction", [-1., 1.])
@pytest.mark.parametrize("compensation,expected", [(0.1, .05), (.52, .03)])
def test_yz_delta_accounts_for_grasp_and_final_actuator_clipping(direction, compensation, expected):
    jacobian = np.column_stack((np.eye(3), np.zeros(3)))

    def torque_forces(q, forces):
        tau = np.zeros(20)
        tau[:3] = forces[1]
        return np.clip(tau, -.5, .5)

    controller = SimpleNamespace(
        pose_type=6, grasp_position_hold_active=True,
        grasp_yz_offset=np.array([0.,-.0032,-.0024]),
        grasp_yz_offset_limited=True,
        grasp_yz_joint_delta=np.zeros(20),
        cfg=RuntimeConfig(hand_limit=1.),
        policy=SimpleNamespace(calc_tau_from_total_forces=torque_forces),
    )
    total = {1: np.array([direction*.65, 0., 0.])}
    hold = {1: np.array([direction*.2, 0., 0.])}
    output = SimpleNamespace(total_forces=total, center_hold_forces=hold, grasp_forces={},
                             grasp_tau=torque_forces(None, total))
    unclipped = output.grasp_tau.copy()
    unclipped[0] += direction*compensation
    final = np.clip(unclipped, -1., 1.)
    speeds = np.arange(20)/100
    with patch("dg5f_grasp_control.ros_debug.tip_jacobian", return_value=jacobian):
        data = build_yz_hold_diagnostics_data(
            controller=controller, output=output, q=np.zeros(20), qdot=speeds,
            now=12.3, unclipped_efforts=unclipped, commanded_efforts=final,
            velocity_valid=True, joint_state_age=.004,
        )
    assert len(data) == 94
    np.testing.assert_allclose(data[84:90], [-.0032,-.0024,.008,0.,0.,1.])
    np.testing.assert_allclose(data[90:], 0.)
    np.testing.assert_allclose(data[:4], [12.3, 1., 1., .004])
    assert data[4] == direction*.2  # allocated hold before policy/actuator clipping
    assert data[24] == pytest.approx(direction*expected)
    np.testing.assert_allclose(data[44:64], final)
    np.testing.assert_allclose(data[64:84], speeds)
    np.testing.assert_allclose(output.total_forces[1], [direction*.65, 0., 0.])
    np.testing.assert_allclose(output.center_hold_forces[1], [direction*.2, 0., 0.])


def test_inactive_or_teaching_snapshot_cannot_replay_old_hold_torque():
    controller = SimpleNamespace(pose_type=6, grasp_position_hold_active=True, cfg=RuntimeConfig())
    final = np.arange(20)/10
    data = build_yz_hold_diagnostics_data(
        controller=controller, output=None, q=np.zeros(20), qdot=np.zeros(20),
        now=15., unclipped_efforts=final, commanded_efforts=final,
        velocity_valid=False, joint_state_age=-1.,
    )
    np.testing.assert_allclose(data[:4], [15., 0., 0., -1.])
    np.testing.assert_allclose(data[4:44], 0.)
    np.testing.assert_allclose(data[44:64], final)
    np.testing.assert_allclose(data[84:], [0.,0.,.008,0.,0.,0.,0.,0.,0.,0.])


def test_console_line_keeps_allocated_applied_command_and_speed_on_same_joint():
    from dg5f_grasp_control.ros_debug import format_yz_hold_log
    packet = [12., 1., 1., .003]+[0.]*80
    packet[4+6] = -.08
    packet[24+6] = -.02
    packet[44+6] = -.7
    packet[44+15] = 1.2
    packet[64+6] = np.deg2rad(.25)
    packet[64+18] = np.deg2rad(2.)
    line = format_yz_hold_log(packet, status="LIMITED_NET_FORCE", phase="rotation_reached",
                              error=[.01,.008,-.002])
    assert "eYZ=(+8.00,-2.00)mm" in line
    assert "joint_2_3: yz_alloc=-0.0800 yz_after=-0.0200 cmd=-0.7000Nm qdot=+0.25deg/s" in line
    assert "cmd_max=+1.2000@joint_4_4" in line
    assert "qdot_max=+2.00@joint_5_3" in line
    assert "status=LIMITED_NET_FORCE" in line
    assert "\n" not in line
    target_line = format_yz_hold_log(packet+[-.0032,-.0024,.004,0.,0.,1.],
                                    status="LIMITED_TASK_OFFSET",phase="idle",error=[0.,.008,-.002])
    assert "pdCorrection=4.000/4.000mm" in target_line
    assert "clamped=1" in target_line
    packet[2] = 0.
    missing = format_yz_hold_log(packet, status="ACTIVE", phase="idle", error=[0.,0.,0.])
    assert "qdot=Unavailable" in missing
    assert "qdot_max=Unavailable" in missing
    packet[2], packet[3] = 1., .2
    assert "qdot=Unavailable" in format_yz_hold_log(packet, status="ACTIVE", phase="idle", error=[0.,0.,0.])


@pytest.mark.parametrize("pose,reference,fingers,output", [
    (5, [0.,0.,0.], [1,2,3,4,5], object()),
    (6, None, [1,2,3,4,5], object()),
    (6, [0.,0.,0.], [1,2,3], object()),
    (6, [0.,0.,0.], [1,2,3,4,5], None),
])
def test_unrelated_modes_have_no_periodic_console_dump(pose, reference, fingers, output, capsys):
    from dg5f_grasp_control.grasp_real_node import GraspRealRunner
    runner = GraspRealRunner.__new__(GraspRealRunner)
    runner.controller = SimpleNamespace(pose_type=pose, grasp_position_reference=reference, use_fingers=fingers)
    runner._print_yz_diagnostics(1., output, np.zeros(20), np.zeros(20))
    assert capsys.readouterr().out == ""


def test_ring_snapshot_matches_model_and_signed_command_counterfactual():
    from dg5f_grasp_control.grasp_controller import GraspController
    from dg5f_grasp_control.kinematics import set_hand_side, tip_jacobian
    from dg5f_grasp_control.poses import RIGHT_HAND_PRE_ROTATION_2_POSE
    set_hand_side("right")
    c = GraspController(RuntimeConfig(hand_side="right"), log=None)
    try:
        c.apply_pose_type(6, 0.)
        c.apply_grasp_type(5, 0.)
        c.grasp_position_hold_active = True
        c.grasp_yz_joint_delta[12] = -.0123
        q = RIGHT_HAND_PRE_ROTATION_2_POSE.copy()
        grasp = {i: np.zeros(3) for i in range(1,6)}
        hold = {i: np.zeros(3) for i in range(1,6)}
        grasp[4] = np.array([0., 1., 0.])
        hold[4] = np.array([0., -.2, .1])
        total = {i: grasp[i]+hold[i] for i in grasp}
        combined_tau = c.policy.calc_tau_from_total_forces(q, total)
        ordinary_tau = c.policy.calc_tau_from_total_forces(q, grasp)
        output = SimpleNamespace(grasp_forces=grasp, center_hold_forces=hold,
                                 total_forces=total, grasp_tau=combined_tau)
        data = build_yz_hold_diagnostics_data(
            controller=c, output=output, q=q, qdot=np.zeros(20), now=1.,
            unclipped_efforts=combined_tau, commanded_efforts=combined_tau,
            velocity_valid=True, joint_state_age=.005)
        j = tip_jacobian(q, 4)
        np.testing.assert_allclose(data[90:], [(j.T@grasp[4])[0], j[1,0], j[2,0], -.0123])
        assert data[44+12]-data[24+12] == pytest.approx(ordinary_tau[12])
        assert data[24+12] == pytest.approx((j.T@hold[4])[0])
        from dg5f_grasp_control.ros_debug import format_yz_hold_log
        line = format_yz_hold_log(data, status="ACTIVE", phase="idle", error=[0.,.008,.002])
        assert "ringJ1: grasp=" in line
        assert "cmd_noYZ=" in line
        assert "dqIK=-0.705deg" in line
    finally:
        c.close()
        set_hand_side("left")


def test_console_rotation_context_distinguishes_fit_stop_budget_and_timeout():
    from dg5f_grasp_control.ros_debug import format_yz_hold_log
    controller = SimpleNamespace(cfg=RuntimeConfig(alpha1=7.),
        relative_rotation_target_rad=np.deg2rad(5.),relative_rotation_current_rad=np.deg2rad(.7),
        rotation_fit_rms_m=.0052,rotation_fit_drive_scale=0.,grasp_position_rotation_scale=.3,
        relative_rotation_command_moment=0.)
    line = format_yz_hold_log([1.,1.,1.,.001]+[0.]*80,status="ACTIVE",
                              phase="rotation_fit_stopped",error=[0.,0.,0.],controller=controller)
    for text in ["phase=rotation_fit_stopped","ROT alpha=7.00","target=+5.00","fk=+0.70deg",
                 "rms=5.20mm","fitDrive=0%","budget=30%","moment=+0.0000Nm"]:
        assert text in line
    assert "\n" not in line
