import unittest
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.ellipse_estimation import fit_ellipse_section, estimate_thumb_pair_rotation, grasp_rotation_frame, allocate_rotation_wrench, allocate_damped_rotation_wrench
from dg5f_grasp_control.grasp_controller import GraspController
from dg5f_grasp_control.grasp_policy import polygon_centroid_3d


def contacts(angle=0., a=0.04, b=0.02, translation=None):
    t = np.array([0.1, 1., 2.4, 3.5, 5.1])
    normals = np.column_stack((np.cos(t) / a, np.sin(t) / b))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    xy = np.column_stack((a * np.cos(t), b * np.sin(t))) + 0.009 * normals
    c, s = np.cos(angle), np.sin(angle)
    xy = xy @ np.array([[c, s], [-s, c]])
    u = np.array([1., 1., 1.]) / np.sqrt(3)
    v = np.array([-1., 1., 0.]) / np.sqrt(2)
    points = np.array([0.1, -0.02, 0.08]) + xy[:, :1] * u + xy[:, 1:] * v
    if translation is not None:
        points += translation
    return {i + 1: point for i, point in enumerate(points)}


class EllipseRotationTest(unittest.TestCase):
    def controller(self, points=None, grasp_type=5, **gains):
        controller = GraspController(replace(RuntimeConfig(), **gains), log=None)
        self.addCleanup(controller.close)
        controller.apply_grasp_type(grasp_type, now=0.)
        points = contacts() if points is None else points
        points = {i: points[i] for i in controller.use_fingers}
        controller.last_regular_policy_result = SimpleNamespace(
            fingertip_positions=points, cg=polygon_centroid_3d(np.array(list(points.values()))))
        controller.last_regular_policy_fingers = tuple(controller.use_fingers)
        return controller, points

    def feedback(self, controller, points, sample_time, process_time=None):
        if controller.pose_type == 6 and len(controller.relative_rotation_start_fingertips) == 5:
            return controller._calc_relative_rotation_forces(points, sample_time if process_time is None else process_time)
        future = Future()
        ids = sorted(controller.relative_rotation_start_fingertips)
        future.set_result(estimate_thumb_pair_rotation(
            np.array([controller.relative_rotation_start_fingertips[i] for i in ids]),
            np.array([points[i] for i in ids]), controller.rotation_ellipse, ids))
        controller.ellipse_fit_future = future
        controller.ellipse_fit_requested_at = sample_time
        controller.ellipse_fit_requested_mean = np.mean(list(points.values()), axis=0)
        return controller._calc_relative_rotation_forces(points, sample_time if process_time is None else process_time)

    def test_pose2_rotation_pd_tracks_high_alpha_with_reference_profile_unchanged(self):
        from dg5f_grasp_control.ellipse_estimation import allocate_damped_rotation_wrench
        for alpha in [1.,3.-1e-8,3.,3.+1e-8,6.,7.]:
            for direction in [-1.,1.]:
                c,points=self.controller(alpha1=alpha,relative_rotation_reference_ramp_sec=0.,
                                         relative_rotation_force_limit=100.)
                c.pose_type=6
                self.assertTrue(c.prepare_relative_rotation(direction*.3,0.,ellipse=True))
                axis=c.relative_rotation_axis
                p=np.array(list(points.values()))
                c.relative_rotation_angular_velocity=direction*.1
                c.rotation_raw_angular_velocity=direction*.1
                c.rotation_fk_velocities=direction*.1*np.cross(axis,p-p.mean(axis=0))
                c.rotation_fit_drive_scale=1.
                with patch.object(c,"_update_ellipse_rotation_observation",return_value=True), \
                     patch("dg5f_grasp_control.grasp_controller.allocate_damped_rotation_wrench",wraps=allocate_damped_rotation_wrench) as allocate:
                    c._calc_relative_rotation_forces(points,.01)
                    scale=1.+c.cfg.pose2_rotation_alpha_gain_slope*max(0.,(alpha-3.)/3.)
                    self.assertAlmostEqual(allocate.call_args.args[4],direction*5*.4*.3*scale)
                    if alpha == 3.:
                        self.assertAlmostEqual(allocate.call_args.args[4],direction*.6)
                    if alpha == 7.:
                        self.assertAlmostEqual(allocate.call_args.args[4],direction*1.0)
                    self.assertAlmostEqual(allocate.call_args.args[5],-direction*5*.05*.1*scale)

    def test_high_alpha_braking_keeps_scaled_d_without_rearming_p(self):
        from dg5f_grasp_control.ellipse_estimation import allocate_damped_rotation_wrench
        for alpha,expected_d in [(3.,.05),(7.,1./12.)]:
            c,points=self.controller(alpha1=alpha,relative_rotation_reference_ramp_sec=0.)
            c.pose_type=6
            c.prepare_relative_rotation(.3,0.,ellipse=True)
            p=np.array(list(points.values()));axis=c.relative_rotation_axis
            c.relative_rotation_current_rad=.3
            c.relative_rotation_angular_velocity=.1
            c.rotation_raw_angular_velocity=.1
            c.rotation_fk_velocities=.1*np.cross(axis,p-p.mean(axis=0))
            c.rotation_fit_drive_scale=1.
            with patch.object(c,"_update_ellipse_rotation_observation",return_value=True), \
                 patch("dg5f_grasp_control.grasp_controller.allocate_damped_rotation_wrench",wraps=allocate_damped_rotation_wrench) as allocate:
                c._calc_relative_rotation_forces(points,.01)
                self.assertEqual(c.relative_rotation_phase,"rotation_braking")
                self.assertEqual(allocate.call_args.args[4],0.)
                self.assertAlmostEqual(allocate.call_args.args[5],-5*expected_d*.1)
                c.relative_rotation_current_rad=.28
                c._calc_relative_rotation_forces(points,.02)
                self.assertEqual(c.relative_rotation_phase,"rotation_braking")
                self.assertEqual(allocate.call_args.args[4],0.)
                self.assertAlmostEqual(allocate.call_args.args[5],-5*expected_d*.1)

    def test_pose2_invalid_alpha_drive_settings_fail_closed(self):
        for settings in [dict(relative_rotation_alpha1_reference=0.),
                         dict(relative_rotation_alpha1_reference=np.nan),
                         dict(relative_rotation_alpha1_reference=-1.),
                         dict(pose2_rotation_alpha_gain_slope=-1.),dict(pose2_rotation_alpha_gain_slope=np.nan)]:
            c,points=self.controller(**settings)
            c.pose_type=6
            c.prepare_relative_rotation(.3,0.,ellipse=True)
            forces=c._calc_relative_rotation_forces(points,.01)
            self.assertEqual(c.relative_rotation_phase,"rotation_error")
            np.testing.assert_allclose(list(forces.values()),0.)
            self.assertFalse(c.grasp_position_hold_active)

    def test_fit_recovers_offset_contacts_and_tilted_plane(self):
        fit = fit_ellipse_section(np.array(list(contacts().values())))
        self.assertIsNotNone(fit)
        np.testing.assert_allclose(fit.center, [0.1, -0.02, 0.08], atol=1e-6)
        self.assertAlmostEqual(fit.major, 0.04, places=6)
        self.assertAlmostEqual(fit.minor, 0.02, places=6)
        self.assertTrue(fit.orientation_valid)
        self.assertGreater(fit.normal[0], 0)
        self.assertLess(fit.rms, 1e-6)
        self.assertIsNone(fit_ellipse_section(np.zeros((5, 3))))
        self.assertIsNone(fit_ellipse_section(np.full((5, 3), np.nan)))
        self.assertIsNone(fit_ellipse_section(np.zeros((4, 3))))

    def test_axis_pivot_and_pure_rotation_wrench(self):
        for sign in [-1, 1]:
            controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
            self.assertTrue(controller.prepare_relative_rotation(sign * np.deg2rad(10), 0., ellipse=True))
            center, axis = controller.relative_rotation_pivot, controller.relative_rotation_axis
            np.testing.assert_allclose(center, [0.1, -0.02, 0.08], atol=1e-6)
            np.testing.assert_allclose(axis, np.cross(controller.rotation_ellipse.u, controller.rotation_ellipse.v))
            forces = controller._calc_relative_rotation_forces(points, 0.01)
            for finger, force in forces.items():
                radius = points[finger] - center
                self.assertGreater(np.linalg.norm(force), 0)
                self.assertAlmostEqual(np.dot(force, axis), 0, places=10)
            np.testing.assert_allclose(sum(forces.values()), 0., atol=1e-12)
            moment = sum(np.cross(points[i] - center, f) for i, f in forces.items())
            self.assertGreater(sign * np.dot(moment, axis), 0)
            np.testing.assert_allclose(moment, np.dot(moment, axis) * axis, atol=1e-12)

    def test_pose2_uses_fixed_grasp_centroid_without_ellipse_fitting(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.pose_type = 6
        expected_center = controller.last_regular_policy_result.cg.copy()
        ellipse_center = fit_ellipse_section(np.array(list(points.values()))).center
        self.assertGreater(np.linalg.norm(expected_center-ellipse_center), .001)
        with patch("dg5f_grasp_control.grasp_controller.fit_ellipse_section", side_effect=AssertionError("No ellipse in pose-6 rotation")):
            self.assertTrue(controller.prepare_relative_rotation(.3, 0., ellipse=True))
        np.testing.assert_allclose(controller.relative_rotation_pivot, expected_center)
        axis = controller.relative_rotation_axis.copy()
        skew = np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
        angle = .05
        rotation = np.eye(3)+np.sin(angle)*skew+(1-np.cos(angle))*(skew@skew)
        shift = np.array([.001,-.002,.003])
        current = {i: expected_center+rotation@(p-expected_center)+shift for i,p in points.items()}
        forces = self.feedback(controller, current, .05)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, angle, places=8)
        np.testing.assert_allclose(controller.relative_rotation_pivot, expected_center)
        np.testing.assert_allclose(controller.rotation_center_error, shift, atol=1e-12)
        np.testing.assert_allclose(sum(forces.values()), 0., atol=1e-12)
        moment = sum(np.cross(current[i]-expected_center, force) for i, force in forces.items())
        np.testing.assert_allclose(moment, np.dot(moment,axis)*axis, atol=1e-12)
        self.assertGreater(np.dot(moment,axis), 0.)

    def test_pose2_moment_uses_distance_to_axis_not_3d_radius(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0., relative_rotation_force_limit=100.,
                                             pose2_rotation_fit_good_rms_m=.1, pose2_rotation_fit_bad_rms_m=.2)
        controller.pose_type = 6
        self.assertTrue(controller.prepare_relative_rotation(.3, 0., ellipse=True))
        controller._calc_relative_rotation_forces(points, .01)
        moment = controller.relative_rotation_command_moment
        shifted = {i: point+.02*(i-3)*controller.relative_rotation_axis for i,point in points.items()}
        controller._calc_relative_rotation_forces(shifted, .02)
        self.assertAlmostEqual(controller.relative_rotation_command_moment, moment, places=10)

    def test_pose2_five_degree_command_generates_force_in_both_directions(self):
        for degrees in [5, -5]:
            controller, points = self.controller()
            controller.pose_type = 6
            self.assertTrue(controller.prepare_relative_rotation(np.deg2rad(degrees), 0., ellipse=True))
            previous = 0.
            for now in [.05, .1, .25, .5, .75]:
                forces = self.feedback(controller, points, now)
                self.assertEqual(controller.relative_rotation_phase, "rotating")
                self.assertGreater(controller.relative_rotation_command_moment*degrees, 0.)
                self.assertTrue(any(np.linalg.norm(f)>0 for f in forces.values()))
                self.assertGreaterEqual(abs(controller.relative_rotation_command_moment)+1e-12, previous)
                previous = abs(controller.relative_rotation_command_moment)
            self.assertAlmostEqual(previous, 5*controller.cfg.ellipse_rotation_kp*np.deg2rad(15), places=10)

    def test_pose2_startup_assist_fades_with_travel_and_does_not_rearm(self):
        for sign in [-1, 1]:
            controller, points = self.controller(relative_rotation_reference_ramp_sec=0., ellipse_rotation_kd=0.,
                                                 ellipse_rotation_center_kp=0., ellipse_rotation_center_kd=0.)
            controller.pose_type = 6
            controller.prepare_relative_rotation(sign*np.deg2rad(5), 0., ellipse=True)
            for now, travel, expected_error_deg in [(.05,0.,15.),(.1,.5,9.5),(.15,1.,4.),(.2,.25,4.75)]:
                current = contacts(angle=-sign*np.deg2rad(travel))
                self.feedback(controller, current, now)
                self.assertAlmostEqual(controller.relative_rotation_command_moment,
                                       sign*5*controller.cfg.ellipse_rotation_kp*np.deg2rad(expected_error_deg), places=9)
            self.assertAlmostEqual(controller.rotation_startup_travel_rad, np.deg2rad(1), places=10)
            self.feedback(controller, contacts(angle=-sign*np.deg2rad(4.5)), .25)
            self.assertEqual(controller.relative_rotation_phase, "rotation_braking")
            self.feedback(controller, contacts(angle=-sign*np.deg2rad(4.5)), .401)
            self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
            self.assertEqual(controller.relative_rotation_command_moment, 0.)
            controller.prepare_relative_rotation(sign*np.deg2rad(5), .5, ellipse=True)
            self.assertEqual(controller.rotation_startup_travel_rad, 0.)
            self.feedback(controller, points, .55)
            self.assertAlmostEqual(abs(controller.relative_rotation_command_moment), 5*controller.cfg.ellipse_rotation_kp*np.deg2rad(15), places=9)

    def test_pose2_startup_scope_disable_and_invalid_settings(self):
        for degrees, reference, expected_deg in [(3,15,3),(5,0,5),(15,15,15),(20,15,20)]:
            controller, points = self.controller(relative_rotation_reference_ramp_sec=0.,
                                                 pose2_rotation_startup_reference_deg=reference)
            controller.pose_type = 6
            controller.prepare_relative_rotation(np.deg2rad(degrees), 0., ellipse=True)
            self.feedback(controller, points, .05)
            self.assertAlmostEqual(controller.relative_rotation_command_moment, 5*controller.cfg.ellipse_rotation_kp*np.deg2rad(expected_deg), places=9)
        for config in [dict(pose2_rotation_startup_reference_deg=np.nan),dict(pose2_rotation_startup_fade_deg=0.),
                       dict(pose2_rotation_startup_min_deg=-1.)]:
            controller, points = self.controller(**config)
            controller.pose_type = 6
            controller.prepare_relative_rotation(np.deg2rad(5), 0., ellipse=True)
            forces = self.feedback(controller, points, .05)
            self.assertEqual(controller.relative_rotation_phase, "rotation_error")
            np.testing.assert_allclose(list(forces.values()), 0.)

    def test_pose2_cloud_residual_reduces_manipulation_and_prevents_false_reached(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.pose_type = 6
        controller.prepare_relative_rotation(np.deg2rad(5), 0., ellipse=True)
        for time, offset, expected_scale in [(.05,.005,1.),(.1,.00875,.5),(.15,.015,0.)]:
            changed = contacts()
            changed[4] = changed[4]+offset*controller.relative_rotation_axis
            forces = self.feedback(controller, changed, time)
            self.assertAlmostEqual(controller.rotation_fit_rms_m, offset*.4, places=9)
            self.assertAlmostEqual(controller.rotation_fit_drive_scale, expected_scale, places=8)
            if expected_scale == 0.:
                self.assertEqual(controller.relative_rotation_phase, "rotation_braking")
                np.testing.assert_allclose(list(forces.values()), 0., atol=1e-12)
        changed = contacts(angle=-np.deg2rad(5))
        changed[4] += .015*controller.relative_rotation_axis
        self.feedback(controller, changed, .2)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, np.deg2rad(5), places=10)
        self.assertEqual(controller.relative_rotation_phase, "rotation_braking", "A poor fit must brake without falsely declaring the target reached")

    def test_pose2_angle_is_cloud_fit_and_pair_is_diagnostic(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.pose_type = 6
        controller.prepare_relative_rotation(.3, 0., ellipse=True)
        changed = contacts(angle=-.05)
        changed[3] = changed[3]+.01*controller.rotation_ellipse.u
        self.feedback(controller, changed, .05)
        self.assertTrue(controller.rotation_pointcloud_valid)
        self.assertTrue(controller.rotation_pair_angle_valid)
        self.assertGreater(abs(controller.relative_rotation_current_rad-controller.rotation_pair_angle_rad), .005)
        self.assertGreater(controller.rotation_fit_rms_m, .001)
        self.assertIsNone(controller.ellipse_fit_executor)
        controller.cancel_relative_rotation()
        self.assertFalse(controller.rotation_pointcloud_valid)
        self.assertFalse(controller.rotation_pair_angle_valid)
        self.assertEqual(controller.rotation_fit_rms_m, 0.)

    def test_pose2_velocity_uses_jacobian_qdot_without_integrating_angle(self):
        from dg5f_grasp_control.kinematics import set_hand_side, tip_position, tip_jacobian
        from dg5f_grasp_control.poses import RIGHT_HAND_PRE_ROTATION_2_POSE
        from dg5f_grasp_control.ellipse_estimation import planar_cloud_angular_velocity
        set_hand_side("right")
        self.addCleanup(lambda: set_hand_side("left"))
        q = RIGHT_HAND_PRE_ROTATION_2_POSE.copy()
        points = {i:tip_position(q,i) for i in range(1,6)}
        controller, _ = self.controller(points=points, hand_side="right", relative_rotation_reference_ramp_sec=0.)
        controller.pose_type = 6
        controller.sync_joint_state(q)
        controller.prepare_relative_rotation(.3, 0., ellipse=True)
        controller._calc_relative_rotation_forces(points, .01, np.zeros(20))
        qdot = np.linspace(-.1, .2, 20)
        velocities = np.array([tip_jacobian(q,i)@qdot[4*(i-1):4*i] for i in range(1,6)])
        expected = planar_cloud_angular_velocity(np.array(list(points.values())), velocities, controller.rotation_ellipse)
        self.assertGreater(abs(expected), .001)
        controller._calc_relative_rotation_forces(points, .02, qdot)
        alpha = 1-np.exp(-.01/controller.cfg.pose2_rotation_velocity_filter_sec)
        self.assertAlmostEqual(controller.relative_rotation_angular_velocity, alpha*expected, places=10)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, 0., places=10)
        controller._calc_relative_rotation_forces(points, .03, np.zeros(20))
        self.assertAlmostEqual(controller.relative_rotation_angular_velocity, (1-alpha)*alpha*expected, places=10)

    def test_pose2_cloud_observation_after_stop_does_not_restart_force(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.pose_type = 6
        controller.prepare_relative_rotation(np.deg2rad(5), 0., ellipse=True)
        self.feedback(controller, contacts(angle=-np.deg2rad(4.5)), .05)
        self.assertEqual(controller.relative_rotation_phase, "rotation_braking")
        self.feedback(controller, contacts(angle=-np.deg2rad(4.5)), .201)
        self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
        forces = self.feedback(controller, contacts(angle=-np.deg2rad(7)), .25)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, np.deg2rad(7), places=10)
        self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
        np.testing.assert_allclose(list(forces.values()), 0.)
        self.assertEqual(controller.relative_rotation_command_moment, 0.)

    def test_pose2_cloud_invalid_settings_or_velocity_remove_manipulation(self):
        for config in [dict(pose2_rotation_velocity_filter_sec=0.),dict(pose2_rotation_fit_good_rms_m=-1.),
                       dict(pose2_rotation_fit_bad_rms_m=.001),dict(pose2_rotation_fit_bad_rms_m=np.nan)]:
            controller, points = self.controller(**config)
            controller.pose_type = 6
            controller.prepare_relative_rotation(.3, 0., ellipse=True)
            forces = self.feedback(controller, points, .05)
            self.assertEqual(controller.relative_rotation_phase, "rotation_error")
            np.testing.assert_allclose(list(forces.values()), 0.)
        controller, points = self.controller()
        controller.pose_type = 6
        controller.prepare_relative_rotation(.3, 0., ellipse=True)
        forces = controller._calc_relative_rotation_forces(points, .05, np.full(20, np.nan))
        self.assertEqual(controller.relative_rotation_phase, "rotation_error")
        np.testing.assert_allclose(list(forces.values()), 0.)

    def test_pose2_target_crossing_brakes_and_latches_in_both_directions(self):
        for sign in [-1,1]:
            controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
            controller.pose_type = 6
            controller.prepare_relative_rotation(sign*np.deg2rad(5), 0., ellipse=True)
            self.feedback(controller, contacts(angle=-sign*np.deg2rad(2)), .05)
            self.assertEqual(controller.relative_rotation_phase, "rotating")
            forces = self.feedback(controller, contacts(angle=-sign*np.deg2rad(8)), .1)
            self.assertEqual(controller.relative_rotation_phase, "rotation_braking")
            self.assertFalse(controller.prepare_relative_rotation(.1, .11, ellipse=True))
            self.assertAlmostEqual(controller.relative_rotation_command_moment, 0., places=10)
            self.feedback(controller, contacts(angle=-sign*np.deg2rad(8)), .251)
            self.assertEqual(controller.relative_rotation_phase, "rotation_stopped")
            self.feedback(controller, points, .3)
            self.assertEqual(controller.relative_rotation_phase, "rotation_stopped")
            self.assertEqual(controller.relative_rotation_command_moment, 0.)

    def test_pose2_bad_fit_keeps_passive_braking_then_expires(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.pose_type = 6
        controller.prepare_relative_rotation(.3, 0., ellipse=True)
        axis = controller.relative_rotation_axis
        points = {i:p.copy() for i,p in points.items()}
        points[4] += .02*axis
        mean = np.mean(list(points.values()),axis=0)
        def jac(q, finger, eps=1e-6):
            value=np.zeros((3,4));value[:,0]=np.cross(axis,points[finger]-mean)
            return value
        qdot=np.zeros(20);qdot[::4]=1.
        with patch("dg5f_grasp_control.grasp_controller.tip_jacobian", side_effect=jac):
            forces=controller._calc_relative_rotation_forces(points,.05,qdot)
            self.assertEqual(controller.rotation_fit_drive_scale,0.)
            self.assertEqual(controller.relative_rotation_phase,"rotation_braking")
            self.assertLess(controller.relative_rotation_command_moment,0.)
            power=sum(np.dot(forces[i],jac(None,i)@qdot[4*(i-1):4*i]) for i in points)
            self.assertLess(power,0.)
            # A recovered fit must not re-enable the P drive once braking has begun.
            controller._calc_relative_rotation_forces(controller.relative_rotation_start_fingertips,.1,qdot)
            self.assertEqual(controller.relative_rotation_phase,"rotation_braking")
            self.assertLessEqual(controller.relative_rotation_command_moment,0.)
            forces=controller._calc_relative_rotation_forces(points,.551,qdot)
            self.assertEqual(controller.relative_rotation_phase,"rotation_brake_timeout")
            np.testing.assert_allclose(list(forces.values()),0.)

    def test_damping_allocator_rejects_positive_power(self):
        points=np.array(list(contacts().values()))
        center=points.mean(axis=0)
        axis=fit_ellipse_section(points).normal
        velocities=np.cross(axis,points-center)
        for limit in [10., .01]:
            braking,hold=allocate_damped_rotation_wrench(points,velocities,center,axis,0.,-.05,np.zeros(3),limit)
            self.assertLess(np.sum(braking*velocities),0.)
            np.testing.assert_allclose(braking.sum(axis=0),0.,atol=1e-12)
            self.assertLessEqual(np.linalg.norm(braking+hold,axis=1).max(),limit+1e-12)
            wrong,_=allocate_damped_rotation_wrench(points,velocities,center,axis,0.,.05,np.zeros(3),limit)
            np.testing.assert_allclose(wrong,0.,atol=1e-12)
        self.assertIsNone(allocate_damped_rotation_wrench(points,velocities*np.nan,center,axis,0.,-.05,np.zeros(3),1.))

    def test_pose2_centroid_hold_persists_after_goal_and_observation_window(self):
        controller, points=self.controller(relative_rotation_reference_ramp_sec=0.,ellipse_rotation_center_kd=0.)
        controller.pose_type=6
        controller.prepare_relative_rotation(.3,0.,ellipse=True)
        reference=controller.grasp_position_reference.copy()
        shift=np.array([0.,.001,0.])
        self.feedback(controller,{i:p+shift for i,p in points.items()},.05)
        last=sum(controller.rotation_center_hold_forces.values())
        self.assertGreater(np.linalg.norm(last), .01)
        self.assertLess(controller.grasp_yz_offset @ shift, 0.)
        axis=controller.relative_rotation_axis
        skew=np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
        r=np.eye(3)+np.sin(.3)*skew+(1-np.cos(.3))*(skew@skew)
        goal={i:reference+r@(p-reference)+shift for i,p in points.items()}
        for now in [.1,.175,.251,2.]:
            self.feedback(controller,goal,now)
            hold = sum(controller.rotation_center_hold_forces.values())
            self.assertGreater(np.linalg.norm(hold), .01)
            self.assertLessEqual(np.linalg.norm(hold), controller.cfg.ellipse_rotation_center_force_limit+1e-12)
            self.assertLessEqual(np.linalg.norm(controller.grasp_yz_offset), controller.cfg.pose2_yz_offset_limit_m+1e-12)
            self.assertTrue(controller.grasp_position_hold_active)
        self.assertEqual(controller.relative_rotation_phase,"rotation_reached")
        self.assertEqual(controller.relative_rotation_command_moment,0.)

    def test_pose2_timeout_brakes_and_invalid_brake_config_stops(self):
        controller,points=self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.pose_type=6
        controller.prepare_relative_rotation(.3,0.,ellipse=True)
        self.feedback(controller,points,1.)
        self.assertEqual(controller.relative_rotation_phase,"rotation_braking")
        self.feedback(controller,points,1.151)
        self.assertEqual(controller.relative_rotation_phase,"rotation_timeout")
        for config in [dict(pose2_rotation_hold_fade_sec=0.),dict(pose2_rotation_stop_speed_deg_s=-1.),
                       dict(pose2_rotation_brake_timeout_sec=.1),dict(pose2_rotation_angle_period_sec=np.nan)]:
            controller,points=self.controller(**config)
            controller.pose_type=6
            controller.prepare_relative_rotation(.3,0.,ellipse=True)
            forces=self.feedback(controller,points,.05)
            self.assertEqual(controller.relative_rotation_phase,"rotation_error")
            np.testing.assert_allclose(list(forces.values()),0.)

    def test_pose2_anticipates_fast_approach_before_target_crossing(self):
        controller, points=self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.pose_type=6
        controller.prepare_relative_rotation(np.deg2rad(5),0.,ellipse=True)
        current=contacts(angle=-np.deg2rad(2))
        axis=controller.relative_rotation_axis
        mean=np.mean(list(current.values()),axis=0)
        def jac(q,finger,eps=1e-6):
            value=np.zeros((3,4));value[:,0]=3.*np.cross(axis,current[finger]-mean)
            return value
        qdot=np.zeros(20);qdot[::4]=1.
        with patch("dg5f_grasp_control.grasp_controller.tip_jacobian",side_effect=jac):
            controller._calc_relative_rotation_forces(current,.05,qdot)
        self.assertAlmostEqual(controller.relative_rotation_current_rad,np.deg2rad(2),places=10)
        self.assertGreater(controller.relative_rotation_error_rad,np.deg2rad(1))
        self.assertEqual(controller.relative_rotation_phase,"rotation_braking")
        self.assertLess(controller.relative_rotation_command_moment,0.)

    def test_pose2_startup_fades_on_speed_before_one_degree(self):
        for sign in [-1,1]:
            controller,points=self.controller(relative_rotation_reference_ramp_sec=0.,ellipse_rotation_kd=0.,
                                               ellipse_rotation_center_kp=0.,ellipse_rotation_center_kd=0.)
            controller.pose_type=6
            controller.prepare_relative_rotation(sign*np.deg2rad(5),0.,ellipse=True)
            axis=controller.relative_rotation_axis
            mean=np.mean(list(points.values()),axis=0)
            rate={"value":.1}
            def jac(q,finger,eps=1e-6):
                value=np.zeros((3,4));value[:,0]=rate["value"]*np.cross(axis,points[finger]-mean)
                return value
            qdot=np.zeros(20);qdot[::4]=sign
            with patch("dg5f_grasp_control.grasp_controller.tip_jacobian",side_effect=jac):
                for now in [.01,.015]:
                    controller._calc_relative_rotation_forces(points,now,qdot)
                    self.assertIsNone(controller.rotation_startup_fade_started_at)
                controller._calc_relative_rotation_forces(points,.02,qdot)
                self.assertAlmostEqual(controller.rotation_startup_fade_started_at,.02)
                self.assertAlmostEqual(abs(controller.relative_rotation_command_moment),5*controller.cfg.ellipse_rotation_kp*np.deg2rad(15),places=9)
                controller._calc_relative_rotation_forces(points,.035,qdot)
                self.assertAlmostEqual(abs(controller.relative_rotation_command_moment),5*controller.cfg.ellipse_rotation_kp*np.deg2rad(10),places=9)
                controller._calc_relative_rotation_forces(points,.05,qdot)
                self.assertAlmostEqual(abs(controller.relative_rotation_command_moment),5*controller.cfg.ellipse_rotation_kp*np.deg2rad(5),places=9)
                # No angle integration or 1-degree travel is needed to remove the boost.
                self.assertAlmostEqual(controller.rotation_startup_travel_rad,0.,places=10)
                rate["value"]=-.1
                controller._calc_relative_rotation_forces(points,.06,qdot)
                self.assertAlmostEqual(abs(controller.relative_rotation_command_moment),5*controller.cfg.ellipse_rotation_kp*np.deg2rad(5),places=9)
                controller.prepare_relative_rotation(sign*np.deg2rad(5),.1,ellipse=True)
                self.assertIsNone(controller.rotation_startup_fade_started_at)
                self.assertIsNone(controller.rotation_startup_motion_since)
                rate["value"]=0.
                controller._calc_relative_rotation_forces(points,.11,qdot)
                self.assertAlmostEqual(abs(controller.relative_rotation_command_moment),5*controller.cfg.ellipse_rotation_kp*np.deg2rad(15),places=9)

    def test_pose2_startup_speed_rejects_noise_reverse_and_interrupted_motion(self):
        controller,points=self.controller(relative_rotation_reference_ramp_sec=0.,ellipse_rotation_kd=0.)
        controller.pose_type=6
        controller.prepare_relative_rotation(np.deg2rad(5),0.,ellipse=True)
        axis=controller.relative_rotation_axis
        mean=np.mean(list(points.values()),axis=0)
        rate={"value":0.}
        def jac(q,finger,eps=1e-6):
            value=np.zeros((3,4));value[:,0]=rate["value"]*np.cross(axis,points[finger]-mean)
            return value
        qdot=np.zeros(20);qdot[::4]=1.
        with patch("dg5f_grasp_control.grasp_controller.tip_jacobian",side_effect=jac):
            for now,speed in [(.01,.1),(.015,0.),(.02,.1),(.025,-.1),(.03,-.1),(.04,np.deg2rad(1))]:
                rate["value"]=speed
                controller._calc_relative_rotation_forces(points,now,qdot)
                self.assertIsNone(controller.rotation_startup_fade_started_at)
                self.assertAlmostEqual(controller.relative_rotation_command_moment,5*controller.cfg.ellipse_rotation_kp*np.deg2rad(15),places=9)

    def test_pose2_startup_speed_invalid_settings_fail_closed(self):
        for config in [dict(pose2_rotation_startup_speed_deg_s=0.),dict(pose2_rotation_startup_detect_sec=np.nan),
                       dict(pose2_rotation_startup_fade_sec=-1.)]:
            controller,points=self.controller(**config)
            controller.pose_type=6
            controller.prepare_relative_rotation(np.deg2rad(5),0.,ellipse=True)
            forces=self.feedback(controller,points,.05)
            self.assertEqual(controller.relative_rotation_phase,"rotation_error")
            np.testing.assert_allclose(list(forces.values()),0.)

    def test_feedback_measures_thumb_middle_angle_despite_translation(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
        self.assertTrue(controller.prepare_relative_rotation(np.deg2rad(10), 0., ellipse=True))
        # The fixture's U,V normal points -X, so positive fixture rotation is negative command rotation.
        points = contacts(angle=-np.deg2rad(10), translation=np.array([0.002, 0.001, -0.001]))
        forces = self.feedback(controller, points, 0.05)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, np.deg2rad(10), places=5)
        self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
        self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_other_finger_motion_does_not_affect_pair_angle(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(np.deg2rad(20), 0., ellipse=True)
        points = contacts(angle=-np.deg2rad(5))
        for finger in [2, 4, 5]:
            points[finger] = points[finger] + np.array([.02, -.03, .01]) * finger
        self.feedback(controller, points, .05)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, np.deg2rad(5), places=5)

    def test_circle_rotation_allowed_with_correct_signed_feedback(self):
        controller, _ = self.controller(contacts(a=.03, b=.03))
        self.assertTrue(controller.prepare_relative_rotation(.1, 0., ellipse=True))
        self.assertFalse(controller.rotation_ellipse.orientation_valid)
        self.feedback(controller, contacts(angle=-.05, a=.03, b=.03), .05)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, .05, places=5)

    def test_angle_limits_and_stale_grasp_composition_rejected(self):
        controller, _ = self.controller()
        for angle in [np.nan, 0., np.deg2rad(46)]:
            with self.assertRaises(ValueError):
                controller.prepare_relative_rotation(angle, 0., ellipse=True)
        controller.apply_grasp_type(4, now=.1)
        self.assertFalse(controller.prepare_relative_rotation(.1, .1, ellipse=True))

    def test_rotation_all_regular_grasp_modes_and_runtime_pair_fallback(self):
        for grasp_type in [1, 2, 3, 4, 5]:
            for sign in [-1, 1]:
                controller, start = self.controller(grasp_type=grasp_type, relative_rotation_reference_ramp_sec=0.)
                self.assertTrue(controller.prepare_relative_rotation(sign * .2, 0., ellipse=True))
                reference = controller.rotation_ellipse
                n = reference.normal
                self.assertGreaterEqual(n[0], 0.)
                if grasp_type != 5:
                    np.testing.assert_allclose(reference.center, controller.last_regular_policy_result.cg)
                force = controller._calc_relative_rotation_forces(start, .01)
                self.assertEqual(set(force), set(controller.use_fingers))
                self.assertTrue(any(np.linalg.norm(f) > 0 for f in force.values()))
                np.testing.assert_allclose(sum(force.values()), 0., atol=1e-12)
                skew = np.array([[0., -n[2], n[1]], [n[2], 0., -n[0]], [-n[1], n[0], 0.]])
                angle = sign * .05
                rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
                current = {i: reference.center + rotation @ (p - reference.center) for i, p in start.items()}
                forces = self.feedback(controller, current, .05)
                self.assertAlmostEqual(controller.relative_rotation_current_rad, angle, places=6)
                self.assertEqual(controller.relative_rotation_phase, "rotating")
                # 2F-I must use thumb->index, 2F-M and all larger grasps use thumb->middle.
                partner = 3 if 3 in start else 2
                self.assertIn(partner, start)
                np.testing.assert_allclose(sum(forces.values()), 0., atol=1e-12)
                np.testing.assert_allclose(controller.rotation_center_error, 0., atol=1e-12)
                controller.apply_grasp_type(-1, .06)
                self.assertIsNone(controller.rotation_ellipse)

    def test_three_four_finger_planes_and_two_finger_hint_validation(self):
        points = np.array(list(contacts().values()))
        for count in [3, 4]:
            frame = grasp_rotation_frame(points[:count], points[:count].mean(axis=0), [-1, 0, 0])
            self.assertIsNotNone(frame)
            centered = points[:count] - points[:count].mean(axis=0)
            np.testing.assert_allclose(centered @ frame.normal, 0., atol=1e-12)
        frame = grasp_rotation_frame(points[:2], points[:2].mean(axis=0), [-1, 0, 0])
        np.testing.assert_allclose(frame.normal, [1, 0, 0])
        self.assertIsNone(grasp_rotation_frame([[0, 0, 0], [1, 0, 0]], [.5, 0, 0], [1, 0, 0]))
        self.assertIsNone(grasp_rotation_frame([[0, 0, 0], [0, 1, 0], [0, 2, 0]], [0, 1, 0], [1, 0, 0]))
        self.assertIsNone(grasp_rotation_frame(points[:2], [0, 0, 0], [np.nan, 0, 0]))

    def test_actual_worker_supports_noncontiguous_two_finger_ids(self):
        for grasp_type in [1, 2]:
            controller, start = self.controller(grasp_type=grasp_type, relative_rotation_reference_ramp_sec=0.)
            self.assertTrue(controller.prepare_relative_rotation(.2, 0., ellipse=True))
            reference = controller.rotation_ellipse
            n = reference.normal
            skew = np.array([[0., -n[2], n[1]], [n[2], 0., -n[0]], [-n[1], n[0], 0.]])
            rotation = np.eye(3) + np.sin(.05) * skew + (1 - np.cos(.05)) * (skew @ skew)
            current = {i: reference.center + rotation @ (p - reference.center) for i, p in start.items()}
            controller._calc_relative_rotation_forces(current, .051)
            controller.ellipse_fit_future.result(timeout=2.)
            controller._calc_relative_rotation_forces(current, .06)
            self.assertAlmostEqual(controller.relative_rotation_current_rad, .05, places=6)
            missing = dict(current)
            del missing[1]
            forces = controller._calc_relative_rotation_forces(missing, .07)
            self.assertEqual(controller.relative_rotation_phase, "rotation_error")
            self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_contact_correspondence_resolves_circle_and_half_turn(self):
        for a, b in [(.03, .03), (.0301, .03), (.04, .02)]:
            start = np.array(list(contacts(a=a, b=b).values()))
            initial = fit_ellipse_section(start)
            for angle in [-.2, .2, np.deg2rad(179)]:
                present = np.array(list(contacts(angle=-angle, a=a, b=b,
                    translation=np.array([.002, -.001, .001])).values()))
                measured = estimate_thumb_pair_rotation(start, present, initial)
                self.assertAlmostEqual(measured, angle, places=5)

    def test_fingertip_separation_change_is_ignored(self):
        controller, start = self.controller(contacts(a=.03, b=.03))
        controller.prepare_relative_rotation(.1, 0., ellipse=True)
        for i, scale in enumerate([.1, 3., 1e-7]):
            changed = dict(start)
            midpoint = (start[1] + start[3]) / 2
            changed[1] = midpoint + scale * (start[1] - midpoint)
            changed[3] = midpoint + scale * (start[3] - midpoint)
            self.feedback(controller, changed, (i + 1) * .05)
            self.assertEqual(controller.relative_rotation_phase, "rotating")
            self.assertAlmostEqual(controller.relative_rotation_current_rad, 0., places=6)

    def test_pair_angle_uses_fixed_uv_plane_and_rejects_only_zero_projection(self):
        start = np.array(list(contacts().values()))
        plane = fit_ellipse_section(start)
        changed = start.copy()
        changed[2] += plane.normal * .1
        self.assertAlmostEqual(estimate_thumb_pair_rotation(start, changed, plane), 0., places=6)
        changed[2] = changed[0]
        self.assertIsNone(estimate_thumb_pair_rotation(start, changed, plane))
        changed[2] = changed[0] + plane.normal * .1
        self.assertIsNone(estimate_thumb_pair_rotation(start, changed, plane))
        self.assertIsNone(estimate_thumb_pair_rotation(start, np.full((5, 3), np.nan), plane))

    def test_middle_preferred_and_index_fallback_uses_active_ids(self):
        start = np.array(list(contacts().values()))
        plane = fit_ellipse_section(start)
        present = np.array(list(contacts(angle=-.2).values()))
        # Index can move independently when middle is present.
        disturbed = present.copy()
        disturbed[1] += np.array([.05, -.03, .01])
        self.assertAlmostEqual(estimate_thumb_pair_rotation(start, disturbed, plane), .2, places=6)
        for ids in [(1, 2), (5, 2, 1, 4)]:
            rows = np.array(ids) - 1
            self.assertAlmostEqual(estimate_thumb_pair_rotation(start[rows], present[rows], plane, ids), .2, places=6)
        for ids in [(2, 3), (1, 4), (1, 1, 3)]:
            rows = np.array(ids) - 1
            self.assertIsNone(estimate_thumb_pair_rotation(start[rows], present[rows], plane, ids))

    def test_fit_failure_staleness_timeout_limits_and_release(self):
        for reason in ["invalid", "stale", "timeout", "gain", "missing"]:
            controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
            controller.prepare_relative_rotation(.1, 0., ellipse=True)
            now = .01
            if reason == "invalid":
                future = Future(); future.set_result(None)
                controller.ellipse_fit_future = future
                controller.ellipse_fit_requested_at = .005
            elif reason == "stale":
                now = .2
            elif reason == "timeout":
                now = controller.cfg.relative_rotation_timeout_sec
            elif reason == "gain":
                controller.update_config(replace(controller.cfg, ellipse_rotation_kp=np.nan))
            elif reason == "missing":
                points = {i: p for i, p in points.items() if i != 5}
            forces = controller._calc_relative_rotation_forces(points, now)
            self.assertIn(controller.relative_rotation_phase, {"rotation_error", "rotation_timeout"})
            self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0., relative_rotation_force_limit=.001)
        controller.prepare_relative_rotation(.1, 0., ellipse=True)
        forces = controller._calc_relative_rotation_forces(points, .01)
        self.assertTrue(all(np.linalg.norm(f) <= .001000001 for f in forces.values()))
        controller.apply_grasp_type(-1, .02)
        self.assertIsNone(controller.rotation_ellipse)
        self.assertEqual(controller.relative_rotation_phase, "idle")

    def test_pending_worker_never_blocks_force_calculation(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(.1, 0., ellipse=True)
        controller.ellipse_fit_future = Future()  # Deliberately never completes.
        controller.ellipse_fit_requested_at = .05
        forces = controller._calc_relative_rotation_forces(points, .1)
        self.assertEqual(controller.relative_rotation_phase, "rotating")
        self.assertTrue(any(np.linalg.norm(f) > 0 for f in forces.values()))
        forces = controller._calc_relative_rotation_forces(points, .2)
        self.assertEqual(controller.relative_rotation_phase, "rotation_error")
        self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_real_worker_updates_then_cancel_discards_pending_data(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(np.deg2rad(20), 0., ellipse=True)
        points = contacts(angle=-np.deg2rad(5))
        controller._calc_relative_rotation_forces(points, .051)
        self.assertIsNotNone(controller.ellipse_fit_future)
        controller.ellipse_fit_future.result(timeout=2.)
        controller._calc_relative_rotation_forces(points, .06)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, np.deg2rad(5), places=5)
        controller.cancel_relative_rotation()
        self.assertIsNone(controller.ellipse_fit_future)
        self.assertIsNone(controller.rotation_ellipse)

    def test_command_already_within_one_degree_tolerance_stops_without_force(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(np.deg2rad(.2), 0., ellipse=True)
        forces = controller._calc_relative_rotation_forces(points, .01)
        self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
        self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_damping_opposes_velocity_in_both_directions(self):
        for velocity in [-2., 0., 2.]:
            controller, points = self.controller(relative_rotation_reference_ramp_sec=0.,
                                                  ellipse_rotation_kp=.5, ellipse_rotation_kd=.05)
            controller.prepare_relative_rotation(.1, 0., ellipse=True)
            controller.relative_rotation_angular_velocity = velocity
            forces = controller._calc_relative_rotation_forces(points, .01)
            np.testing.assert_allclose(sum(forces.values()), 0., atol=1e-12)
            moment = sum(np.cross(points[i] - controller.relative_rotation_pivot, f) for i, f in forces.items())
            np.testing.assert_allclose(moment, controller.relative_rotation_command_moment * controller.relative_rotation_axis, atol=1e-12)
            if velocity == 2.:
                self.assertLess(controller.relative_rotation_command_moment, 0.)

    def test_center_hold_distinguishes_rigid_rotation_from_translation(self):
        for mode in [1, 2, 3, 4, 5]:
            for shift in [np.zeros(3), np.array([.002, -.001, .003])]:
                controller, start = self.controller(grasp_type=mode, relative_rotation_reference_ramp_sec=0.)
                controller.prepare_relative_rotation(.3, 0., ellipse=True)
                n, c = controller.relative_rotation_axis, controller.relative_rotation_pivot
                angle = .1
                current = {}
                for i, p in start.items():
                    r = p - c
                    current[i] = c + r * np.cos(angle) + np.cross(n, r) * np.sin(angle) + n * np.dot(n, r) * (1 - np.cos(angle)) + shift
                forces = self.feedback(controller, current, .05)
                self.assertEqual(controller.relative_rotation_phase, "rotating")
                np.testing.assert_allclose(controller.rotation_center_error, shift, atol=1e-12)
                np.testing.assert_allclose(sum(forces.values()), 0., atol=1e-12)
                hold = sum(controller.rotation_center_hold_forces.values())
                if np.linalg.norm(shift) == 0:
                    np.testing.assert_allclose(hold, 0., atol=1e-12)
                else:
                    self.assertLess(np.dot(hold, shift), 0.)
                    self.assertLessEqual(np.linalg.norm(hold), controller.cfg.ellipse_rotation_center_force_limit + 1e-12)
                for i in forces:
                    self.assertLessEqual(np.linalg.norm(forces[i] + controller.rotation_center_hold_forces[i]), controller.cfg.relative_rotation_force_limit + 1e-12)

    def test_center_sample_uses_worker_timestamp_and_snapshot(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(.3, 0., ellipse=True)
        sample = contacts(angle=-.05, translation=np.array([.001, .002, 0.]))
        controller._calc_relative_rotation_forces(sample, .051)
        controller.ellipse_fit_future.result(timeout=2.)
        controller._calc_relative_rotation_forces(contacts(translation=np.array([.01, 0., 0.])), .06)
        np.testing.assert_allclose(controller.rotation_center_error, [.001, .002, 0.], atol=1e-12)

    def test_center_hold_limit_shutdown_and_reset(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0., relative_rotation_force_limit=.05)
        controller.prepare_relative_rotation(.3, 0., ellipse=True)
        current = contacts(angle=-.05, translation=np.array([.005, .003, .002]))
        rotation = self.feedback(controller, current, .05)
        for i, force in rotation.items():
            self.assertLessEqual(np.linalg.norm(force + controller.rotation_center_hold_forces[i]), .050000001)
        # Reached, error and timeout never leave a cached hold force active.
        for phase in ["rotation_reached", "rotation_error", "rotation_timeout"]:
            controller.relative_rotation_phase = phase
            controller._calc_relative_rotation_forces(current, .06)
            np.testing.assert_allclose(list(controller.rotation_center_hold_forces.values()), 0.)
        controller.cancel_relative_rotation()
        np.testing.assert_array_equal(controller.rotation_center_error, 0.)
        np.testing.assert_array_equal(controller.rotation_center_velocity, 0.)
        self.assertEqual(controller.rotation_center_hold_forces, {})

    def test_excessive_drift_and_invalid_center_gains_stop(self):
        cases = [dict(ellipse_rotation_center_kp=-1.), dict(ellipse_rotation_center_kd=np.nan),
                 dict(ellipse_rotation_center_force_limit=0.), dict(relative_rotation_velocity_alpha=np.nan), {}]
        for gains in cases:
            controller, _ = self.controller(relative_rotation_reference_ramp_sec=0., **gains)
            controller.prepare_relative_rotation(.3, 0., ellipse=True)
            points = contacts(translation=np.array([.03, 0., 0.]) if not gains else None)
            forces = self.feedback(controller, points, .05)
            self.assertEqual(controller.relative_rotation_phase, "rotation_error")
            np.testing.assert_allclose(list(forces.values()), 0.)
            np.testing.assert_allclose(list(controller.rotation_center_hold_forces.values()), 0.)

    def test_allocator_preserves_net_force_and_moment_under_force_scaling(self):
        points = np.array(list(contacts().values()))
        center = np.array([.1, -.02, .08])
        axis = fit_ellipse_section(points).normal
        hold_force = np.array([.2, -.1, .3])
        for limit in [10., .01]:
            rotation, hold = allocate_rotation_wrench(points, center, axis, .02, hold_force, limit)
            np.testing.assert_allclose(rotation.sum(axis=0), 0., atol=1e-12)
            net = hold.sum(axis=0)
            scale = np.dot(net, hold_force) / np.dot(hold_force, hold_force)
            np.testing.assert_allclose(net, scale * hold_force, atol=1e-12)
            moment = np.cross(points - center, rotation + hold).sum(axis=0)
            np.testing.assert_allclose(moment, scale * .02 * axis, atol=1e-12)
            self.assertLessEqual(np.linalg.norm(rotation + hold, axis=1).max(), limit + 1e-12)
        self.assertIsNone(allocate_rotation_wrench(np.zeros((2, 3)), center, axis, .1, hold_force, 1.))
        self.assertIsNone(allocate_rotation_wrench(points * np.nan, center, axis, .1, hold_force, 1.))

    def test_control_step_applies_and_reports_hold_with_existing_grasp(self):
        controller, start = self.controller(relative_rotation_reference_ramp_sec=0.)
        q = np.zeros(20)
        base = controller.policy.calc_grasp_tau(q)
        start_result = replace(base, fingertip_positions=start,
                               cg=polygon_centroid_3d(np.array(list(start.values()))))
        with patch.object(controller.policy, "calc_grasp_tau", return_value=start_result):
            controller.step(q, q, now=0.)
        self.assertTrue(controller.prepare_relative_rotation(.3, 0., ellipse=True))
        points = contacts(angle=-.05, translation=np.array([.002, -.001, 0.]))
        self.feedback(controller, points, .05)
        current_result = replace(start_result, fingertip_positions=points)
        with patch.object(controller.policy, "calc_grasp_tau", return_value=current_result):
            output = controller.step(q, q, now=.06)
            stopped = controller.step(q, q, now=controller.cfg.relative_rotation_timeout_sec)
        self.assertEqual(output.relative_rotation_control_mode, "ellipse_balanced_wrench_center_hold")
        self.assertGreater(np.linalg.norm(sum(output.center_hold_forces.values())), 0.)
        for i in start:
            np.testing.assert_allclose(output.grasp_forces[i], base.grasp_forces[i])
            np.testing.assert_allclose(output.total_forces[i], output.grasp_forces[i]
                                       + output.rotation_forces[i] + output.center_hold_forces[i]
                                       + output.collision_forces[i], atol=1e-12)
        np.testing.assert_allclose(output.grasp_tau, controller.policy.calc_tau_from_total_forces(q, output.total_forces))
        np.testing.assert_allclose(list(stopped.center_hold_forces.values()), 0.)
        np.testing.assert_allclose(list(stopped.rotation_forces.values()), 0.)

    def test_zero_d_gain_preserves_p_force_and_invalid_d_gain_stops(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0., ellipse_rotation_kd=0.)
        controller.prepare_relative_rotation(.1, 0., ellipse=True)
        before = controller._calc_relative_rotation_forces(points, .01)
        controller.relative_rotation_angular_velocity = 2.
        after = controller._calc_relative_rotation_forces(points, .02)
        for finger in before:
            np.testing.assert_allclose(after[finger], before[finger])
        for gain in [-.1, np.nan, np.inf]:
            controller.update_config(replace(controller.cfg, ellipse_rotation_kd=gain))
            controller.relative_rotation_phase = "rotating"
            forces = controller._calc_relative_rotation_forces(points, .03)
            self.assertEqual(controller.relative_rotation_phase, "rotation_error")
            self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_duplicate_feedback_timestamp_stops_without_division_by_zero(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(.1, 0., ellipse=True)
        forces = self.feedback(controller, points, 0., process_time=.01)
        self.assertEqual(controller.relative_rotation_phase, "rotation_error")
        self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_one_degree_stop_latches_in_both_directions(self):
        for direction in [-1, 1]:
            controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
            controller.prepare_relative_rotation(direction * np.deg2rad(15), 0., ellipse=True)
            for time, angle in [(.05, 5.), (.1, 13.99)]:
                self.feedback(controller, contacts(angle=-direction * np.deg2rad(angle)), time)
                self.assertEqual(controller.relative_rotation_phase, "rotating")
            points = contacts(angle=-direction * np.deg2rad(14.01))
            forces = self.feedback(controller, points, .15)
            self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
            self.assertLess(abs(controller.relative_rotation_error_rad), np.deg2rad(1))
            self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))
            self.assertEqual(controller.relative_rotation_command_moment, 0.)
            # Later motion or timeout cannot restart a completed command.
            forces = controller._calc_relative_rotation_forces(contacts(angle=.2), 2.)
            self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
            self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))
            controller.prepare_relative_rotation(.1, 2., ellipse=True)

    def test_speed_drop_does_not_stop_with_large_angle_error(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(np.deg2rad(40), 0., ellipse=True)
        for time, angle in [(.05, 1.), (.1, 1.1), (.15, 1.2), (.2, 2.2)]:
            self.feedback(controller, contacts(angle=-np.deg2rad(angle)), time)
        for time, angle in [(.25, 2.3), (.3, 2.4), (.35, 2.5)]:
            self.feedback(controller, contacts(angle=-np.deg2rad(angle)), time)
            self.assertEqual(controller.relative_rotation_phase, "rotating")
        self.feedback(controller, contacts(angle=-np.deg2rad(2.6)), .4)
        self.assertEqual(controller.relative_rotation_phase, "rotating")

    def test_one_degree_stop_does_not_wait_for_reference_ramp(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=.5)
        controller.prepare_relative_rotation(np.deg2rad(15), 0., ellipse=True)
        forces = self.feedback(controller, contacts(angle=-np.deg2rad(14.1)), .05)
        self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
        self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_one_degree_condition_is_inclusive(self):
        controller, points = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(np.deg2rad(15), 0., ellipse=True)
        controller.relative_rotation_current_rad = controller.relative_rotation_target_rad - np.deg2rad(1)
        forces = controller._calc_relative_rotation_forces(points, .01)
        self.assertEqual(controller.relative_rotation_phase, "rotation_reached")
        self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_no_initial_motion_or_subthreshold_noise_does_not_complete(self):
        for amplitude in [0., .005]:
            controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
            controller.prepare_relative_rotation(np.deg2rad(40), 0., ellipse=True)
            for i in range(1, 10):
                self.feedback(controller, contacts(angle=np.deg2rad(amplitude * (i % 2))), i * .05)
                self.assertEqual(controller.relative_rotation_phase, "rotating")
            forces = controller._calc_relative_rotation_forces(contacts(), 1.)
            self.assertEqual(controller.relative_rotation_phase, "rotation_timeout")
            self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_cached_angle_outside_tolerance_keeps_rotation_active(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(np.deg2rad(40), 0., ellipse=True)
        self.feedback(controller, contacts(angle=-np.deg2rad(1)), .05)
        points = contacts(angle=-np.deg2rad(1.1))
        self.feedback(controller, points, .1)
        controller.ellipse_fit_future = Future()
        controller.ellipse_fit_requested_at = .15
        for time in [.11, .15, .2, .24]:
            controller._calc_relative_rotation_forces(points, time)
            self.assertEqual(controller.relative_rotation_phase, "rotating")

    def test_observation_after_force_stop_never_restarts_rotation(self):
        for phase in ["rotation_reached", "rotation_stopped", "rotation_timeout", "rotation_error"]:
            controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
            controller.prepare_relative_rotation(np.deg2rad(5), 0., ellipse=True)
            self.feedback(controller, contacts(angle=-np.deg2rad(5)), .05)
            controller.relative_rotation_phase = phase
            forces = self.feedback(controller, contacts(angle=-np.deg2rad(7)), .1)
            self.assertEqual(controller.relative_rotation_phase, phase)
            self.assertAlmostEqual(controller.relative_rotation_current_rad, np.deg2rad(7), places=5)
            self.assertAlmostEqual(controller.relative_rotation_error_rad, np.deg2rad(-2), places=5)
            self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))
            self.assertEqual(controller.relative_rotation_command_moment, 0.)

    def test_observation_window_is_from_command_start_and_expires_at_1_5(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(.1, 10., ellipse=True)
        controller.relative_rotation_phase = "rotation_stopped"
        self.feedback(controller, contacts(angle=-.05), 11.49)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, .05, places=5)
        self.feedback(controller, contacts(angle=-.08), 11.5)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, .05, places=5)
        self.assertIsNone(controller.ellipse_fit_future)
        self.assertEqual(controller.relative_rotation_phase, "rotation_stopped")
        self.feedback(controller, contacts(angle=-.09), 12.)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, .05, places=5)

    def test_failed_post_stop_observation_preserves_last_valid_angle_and_stop(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0.)
        controller.prepare_relative_rotation(.1, 0., ellipse=True)
        self.feedback(controller, contacts(angle=-.05), .05)
        controller.relative_rotation_phase = "rotation_stopped"
        future = Future(); future.set_result(None)
        controller.ellipse_fit_future = future
        controller.ellipse_fit_requested_at = .1
        forces = controller._calc_relative_rotation_forces(contacts(), .1)
        self.assertAlmostEqual(controller.relative_rotation_current_rad, .05, places=5)
        self.assertEqual(controller.relative_rotation_phase, "rotation_stopped")
        self.assertTrue(all(np.linalg.norm(f) == 0 for f in forces.values()))

    def test_active_rotation_still_gets_feedback_after_observation_window(self):
        controller, _ = self.controller(relative_rotation_reference_ramp_sec=0., relative_rotation_timeout_sec=3.)
        controller.prepare_relative_rotation(.5, 0., ellipse=True)
        forces = self.feedback(controller, contacts(angle=-.05), 1.6)
        self.assertEqual(controller.relative_rotation_phase, "rotating")
        self.assertAlmostEqual(controller.relative_rotation_current_rad, .05, places=5)
        self.assertTrue(any(np.linalg.norm(f) > 0 for f in forces.values()))


if __name__ == "__main__":
    unittest.main()
