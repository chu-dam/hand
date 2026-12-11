import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.grasp_controller import GraspController
from dg5f_grasp_control.grasp_policy import polygon_centroid_3d
from dg5f_grasp_control.ellipse_estimation import prioritize_hold_forces, allocate_rotation_wrench
from dg5f_grasp_control.kinematics import set_hand_side


def points():
    return {i+1:np.array([.1+h,.035*np.cos(t),.09+.03*np.sin(t)])
            for i,(h,t) in enumerate(zip([-.005,.003,.008,-.002,.001],[0.,1.1,2.4,3.8,5.1]))}


class GraspPositionHoldTest(unittest.TestCase):
    def setUp(self):
        set_hand_side("right")
        self.addCleanup(lambda: set_hand_side("left"))

    def controller(self, **settings):
        c=GraspController(replace(RuntimeConfig(hand_side="right"),ellipse_rotation_center_kd=0.,**settings),log=None)
        self.addCleanup(c.close)
        c.apply_pose_type(6,0.)
        c.apply_grasp_type(5,.01)
        p=points()
        c.last_regular_policy_result=SimpleNamespace(fingertip_positions=p,cg=polygon_centroid_3d(np.array(list(p.values()))))
        c.last_regular_policy_fingers=tuple(c.use_fingers)
        return c,p

    def test_stable_initial_capture_and_reference_survives_commands_and_partial_regrasp(self):
        c,p=self.controller()
        for now in [.02,.1]:
            c._calc_relative_rotation_forces(p,now)
            self.assertIsNone(c.grasp_position_reference)
        c._calc_relative_rotation_forces(p,.221)
        ref=c.grasp_position_reference.copy()
        self.assertTrue(c.grasp_position_hold_active)
        shift=np.array([.002,-.001,.0005])
        moved={i:v+shift for i,v in p.items()}
        forces=c._calc_relative_rotation_forces(moved,.25)
        np.testing.assert_allclose(c.grasp_position_error,shift,atol=1e-12)
        np.testing.assert_allclose(c.grasp_yz_offset, [0.,-shift[1],-shift[2]], atol=1e-12)
        self.assertGreater(np.linalg.norm(c.grasp_position_force), .01)
        np.testing.assert_allclose(sum(forces.values()),0.,atol=1e-12)
        c.last_regular_policy_result=SimpleNamespace(fingertip_positions=moved,cg=ref+shift)
        self.assertTrue(c.prepare_relative_rotation(.1,.3,ellipse=True))
        np.testing.assert_allclose(c.relative_rotation_pivot,ref)
        c.cancel_relative_rotation()
        c._calc_relative_rotation_forces(moved,.32)
        self.assertTrue(c.grasp_position_hold_active)
        c.apply_grasp_type(3,.4,internal=True)
        c._calc_relative_rotation_forces({i:moved[i] for i in c.use_fingers},.41)
        self.assertFalse(c.grasp_position_hold_active)
        np.testing.assert_allclose(c.grasp_position_reference,ref)
        c.apply_grasp_type(5,.5,internal=True)
        c._calc_relative_rotation_forces(moved,.51)
        self.assertTrue(c.grasp_position_hold_active)
        np.testing.assert_allclose(c.grasp_position_reference,ref)
        c.apply_grasp_type(0,.6)
        self.assertIsNone(c.grasp_position_reference)

    def test_high_rms_stop_retains_hold_and_large_drift_fails_closed(self):
        c,p=self.controller()
        c.prepare_relative_rotation(.3,0.,ellipse=True)
        changed={i:v.copy() for i,v in p.items()}
        changed[4] += .02*c.relative_rotation_axis
        changed={i:v+np.array([.001,0.,0.]) for i,v in changed.items()}
        c._calc_relative_rotation_forces(changed,.05)
        self.assertEqual(c.rotation_fit_drive_scale,0.)
        self.assertEqual(c.relative_rotation_phase,"rotation_braking")
        self.assertGreater(np.linalg.norm(c.grasp_position_force),.01)
        c._calc_relative_rotation_forces(changed,.201)
        self.assertEqual(c.relative_rotation_phase,"rotation_fit_stopped")
        self.assertTrue(c.grasp_position_hold_active)
        far={i:v+np.array([0.,.04,0.]) for i,v in p.items()}
        result=c._calc_relative_rotation_forces(far,.3)
        self.assertTrue(c.grasp_position_fault)
        self.assertEqual(c.grasp_position_status,"REFERENCE_LOST")
        self.assertFalse(c.grasp_position_hold_active)
        np.testing.assert_allclose(list(result.values()),0.)
        np.testing.assert_allclose(c.grasp_position_force,0.)
        c.apply_pose_type(6,.4)
        self.assertIsNone(c.grasp_position_reference)
        self.assertFalse(c.grasp_position_fault)

    def test_control_step_applies_hold_after_rotation_is_idle(self):
        c,p=self.controller(pose2_position_reference_settle_sec=0.)
        q=np.zeros(20)
        # Isolate the actuator-budget check from synthetic geometry in this integration fixture.
        base=c.policy.calc_grasp_tau(q)
        c._capture_grasp_position_reference(polygon_centroid_3d(np.array(list(p.values()))),0.)
        moved={i:v+np.array([0.,.001,0.]) for i,v in p.items()}
        result=replace(base,fingertip_positions=moved,cg=polygon_centroid_3d(np.array(list(moved.values()))))
        with patch.object(c.policy,"calc_grasp_tau",return_value=result):
            output=c.step(q,np.zeros(20),.1)
        self.assertTrue(c.grasp_position_hold_active)
        self.assertEqual(output.relative_rotation_control_mode,"grasp_centroid_hold")
        self.assertGreater(np.linalg.norm(sum(output.center_hold_forces.values())),.01)
        for i in moved:
            np.testing.assert_allclose(output.total_forces[i],base.total_forces[i]+output.center_hold_forces[i],atol=1e-12)
        np.testing.assert_allclose(output.grasp_tau,c.policy.calc_tau_from_total_forces(q,output.total_forces),atol=1e-12)

    def test_x_drift_is_observed_but_neither_corrected_nor_latched(self):
        c,p=self.controller()
        c._capture_grasp_position_reference(polygon_centroid_3d(np.array(list(p.values()))),0.)
        moved={i:v+np.array([.04,0.,0.]) for i,v in p.items()}
        c._calc_relative_rotation_forces(moved,.02)
        self.assertAlmostEqual(c.grasp_position_error[0],.04)
        self.assertFalse(c.grasp_position_fault)
        self.assertTrue(c.grasp_position_hold_active)
        np.testing.assert_allclose(c.grasp_yz_offset,0.,atol=1e-15)
        np.testing.assert_allclose(list(c.rotation_center_hold_forces.values()),0.,atol=1e-12)

    def test_yz_pd_uses_current_error_and_matches_joint_pd(self):
        c,_=self.controller()
        c.grasp_position_error=np.array([.02,.0003,-.0004])
        c.grasp_position_velocity=np.array([.1,.0002,-.0001])
        j=np.zeros((5,3,4));j[:,:,:3]=.04*np.eye(3)
        forces,scale=c._yz_position_pd_hold(j)
        np.testing.assert_allclose(c.grasp_yz_offset,[0.,-.0003,.0004])
        self.assertEqual(scale,1.)
        for ji,force in zip(j,forces):
            yz=ji[1:]
            task=np.linalg.solve(yz@yz.T+c.cfg.pose2_yz_ik_damping**2*np.eye(2),
                                 np.column_stack((-c.grasp_position_error[1:],-c.grasp_position_velocity[1:])))
            dq,dqdot=(yz.T@task).T
            np.testing.assert_allclose(ji.T@force,c.cfg.pose2_yz_joint_kp*dq+c.cfg.pose2_yz_joint_kd*dqdot)
            self.assertLess((ji@dq)[1:]@c.grasp_position_error[1:],0.)
            self.assertEqual(force[0],0.)

    def test_pd_never_accumulates_and_zero_error_clears_correction_immediately(self):
        c,_=self.controller()
        c.grasp_position_error=np.array([0.,.001,-.0005])
        j=np.zeros((5,3,4));j[:,:,:3]=.04*np.eye(3)
        first,_=c._yz_position_pd_hold(j)
        for _ in range(100):
            c.grasp_yz_offset=np.array([0.,100.,-100.])  # Old diagnostic state must not feed control.
            current,_=c._yz_position_pd_hold(j)
            np.testing.assert_allclose(current,first)
            np.testing.assert_allclose(c.grasp_yz_offset,[0.,-.001,.0005])
        c.grasp_position_error[:]=0.
        stopped,_=c._yz_position_pd_hold(j)
        np.testing.assert_allclose(stopped,0.)
        np.testing.assert_allclose(c.grasp_yz_offset,0.)
        self.assertFalse(hasattr(c,"grasp_yz_updated_at"))

    def test_pd_damping_opposes_velocity_without_position_error(self):
        c,_=self.controller()
        c.grasp_position_velocity=np.array([.1,.002,-.001])
        j=np.zeros((5,3,4));j[:,:,:3]=.04*np.eye(3)
        forces,_=c._yz_position_pd_hold(j)
        self.assertLess(forces.sum(axis=0)@c.grasp_position_velocity,0.)
        np.testing.assert_allclose(forces[:,0],0.)
        np.testing.assert_allclose(c.grasp_yz_offset,0.)

    def test_yz_damping_is_independent_of_ordinary_pose_damping(self):
        c,_=self.controller()
        c.grasp_position_velocity=np.array([0.,.0002,-.0001])
        j=np.zeros((5,3,4));j[:,:,:3]=.04*np.eye(3)
        before,scale=c._yz_position_pd_hold(j)
        self.assertEqual(scale,1.)
        c.cfg=replace(c.cfg,pose_kd=100.)
        np.testing.assert_allclose(c._yz_position_pd_hold(j)[0],before)
        c.cfg=replace(c.cfg,pose2_yz_joint_kd=c.cfg.pose2_yz_joint_kd*2.)
        np.testing.assert_allclose(c._yz_position_pd_hold(j)[0],2.*before)

    def test_yz_pd_leaves_x_motion_free(self):
        c,_=self.controller()
        c.grasp_position_error=np.array([.02,.0003,0.])
        j=np.tile(.04*np.array([[1.,1.,0.,0.],[1.,0.,0.,0.],[0.,0.,1.,0.]]),(5,1,1))
        forces,scale=c._yz_position_pd_hold(j)
        self.assertEqual(scale,1.)
        np.testing.assert_allclose(forces[:,0],0.)
        dq=c.grasp_yz_joint_delta[:4]
        self.assertLess((j[0]@dq)[1],0.)
        self.assertLess((j[0]@dq)[0],0.)
        self.assertAlmostEqual(dq[1],0.)
        changed=j.copy();changed[:,0,:]=[100.,-50.,23.,9.]
        np.testing.assert_allclose(c._yz_position_pd_hold(changed)[0],forces)

    def test_yz_position_gain_increases_effort_without_changing_pose_gain(self):
        c,_=self.controller()
        j=np.zeros((5,3,4));j[:,:,:3]=.04*np.eye(3)
        c.grasp_position_error=np.array([0.,.0005,0.])
        original_pose_gain=c.cfg.pose_kp
        c.cfg=replace(c.cfg,pose2_yz_joint_kp=.285)
        before=c._yz_position_pd_hold(j)[0]
        c.cfg=replace(c.cfg,pose2_yz_joint_kp=.60)
        after=c._yz_position_pd_hold(j)[0]
        np.testing.assert_allclose(after,before*(.60/.285))
        self.assertEqual(c.cfg.pose_kp,original_pose_gain)
        c.cfg=replace(c.cfg,ellipse_rotation_center_force_limit=.001)
        limited=c._yz_position_pd_hold(j)[0]
        self.assertEqual(c.grasp_yz_limit_reason,"NET_FORCE")
        self.assertLessEqual(np.linalg.norm(limited.sum(axis=0)),.001+1e-12)

    def test_joint_step_limit_preserves_pd_error_bound(self):
        c,_=self.controller(ellipse_rotation_center_force_limit=1000.,pose2_yz_joint_tau_limit=1000.)
        j=np.zeros((5,3,4));j[:,:,:3]=.004*np.eye(3)
        c.grasp_position_error=np.array([0.,.004,0.])
        c.cfg=replace(c.cfg,pose2_yz_joint_step_limit_deg=5.)
        small=c._yz_position_pd_hold(j)[0]
        self.assertEqual(c.grasp_yz_limit_reason,"IK_STEP")
        c.cfg=replace(c.cfg,pose2_yz_joint_step_limit_deg=10.)
        large=c._yz_position_pd_hold(j)[0]
        np.testing.assert_allclose(large,2*small)
        for force in large:
            self.assertAlmostEqual(np.max(np.abs(j[0].T@force))/c.cfg.pose2_yz_joint_kp,np.deg2rad(10.))

    def test_zero_error_does_not_resist_rotation_posture(self):
        c,_=self.controller()
        c.relative_rotation_angular_velocity=1.
        for scale in [.01,.1]:
            j=np.zeros((5,3,4));j[:,:,:3]=scale*np.eye(3)
            np.testing.assert_allclose(c._yz_position_pd_hold(j)[0],0.)

    def test_current_pd_error_clip_is_reported_and_reverses_immediately(self):
        c,p=self.controller(pose2_yz_joint_kp=1.2,ellipse_rotation_center_force_limit=100.,pose2_yz_joint_tau_limit=10.,pose2_yz_joint_step_limit_deg=30.)
        center=polygon_centroid_3d(np.array(list(p.values())))
        c._capture_grasp_position_reference(center,0.)
        moved={i:v+np.array([0.,.01,0.]) for i,v in p.items()}
        c.grasp_position_last_centroid=center+np.array([0.,.01,0.])
        j=np.column_stack((.04*np.eye(3),np.zeros(3)))
        with patch("dg5f_grasp_control.grasp_controller.tip_jacobian",return_value=j):
            c._calc_relative_rotation_forces(moved,.01)
            self.assertEqual(c.grasp_position_status,"LIMITED_POSITION_ERROR")
            np.testing.assert_allclose(c.grasp_yz_offset,[0.,-c.cfg.pose2_yz_offset_limit_m,0.])
            self.assertTrue(c.grasp_position_hold_active)
            moved={i:v-np.array([0.,.003,0.]) for i,v in p.items()}
            c.grasp_position_last_centroid=center-np.array([0.,.003,0.])
            c._calc_relative_rotation_forces(moved,.02)
            self.assertEqual(c.grasp_position_status,"ACTIVE")
            np.testing.assert_allclose(c.grasp_yz_offset,[0.,.003,0.],atol=1e-12)

    def test_saturation_does_not_accumulate_and_pause_clears_diagnostic(self):
        c,p=self.controller(pose2_yz_joint_tau_limit=1e-6)
        c._capture_grasp_position_reference(polygon_centroid_3d(np.array(list(p.values()))),0.)
        moved={i:v+np.array([0.,.003,0.]) for i,v in p.items()}
        j=np.column_stack((.04*np.eye(3),np.zeros(3)))
        with patch("dg5f_grasp_control.grasp_controller.tip_jacobian",return_value=j):
            for now in [.01,.02,.03]:
                c._calc_relative_rotation_forces(moved,now)
                self.assertEqual(c.grasp_position_status,"LIMITED_JOINT_TORQUE")
                np.testing.assert_allclose(c.grasp_yz_offset,[0.,-.003,0.],atol=1e-12)
                for force in c.rotation_center_hold_forces.values():
                    self.assertLessEqual(np.max(np.abs(j.T@force)),1e-6+1e-12)
        c.apply_grasp_type(3,.04,internal=True)
        c._calc_relative_rotation_forces({i:moved[i] for i in c.use_fingers},.05)
        np.testing.assert_allclose(c.grasp_yz_offset,0.)

    def test_invalid_yz_settings_remove_added_forces(self):
        for settings in [dict(pose2_yz_offset_limit_m=0.),dict(pose2_yz_ik_damping=0.),
                         dict(pose2_yz_joint_tau_limit=0.),dict(pose2_yz_joint_kp=np.nan),
                         dict(pose2_yz_joint_step_limit_deg=0.),dict(pose2_yz_joint_kd=np.nan),
                         dict(pose2_yz_joint_kd=-.01)]:
            with self.subTest(settings=settings):
                c,p=self.controller(**settings)
                c._capture_grasp_position_reference(polygon_centroid_3d(np.array(list(p.values()))),0.)
                forces=c._calc_relative_rotation_forces(p,.01)
                self.assertEqual(c.grasp_position_status,"INVALID_YZ_IK")
                self.assertFalse(c.grasp_position_hold_active)
                np.testing.assert_allclose(list(forces.values()),0.)
                np.testing.assert_allclose(list(c.rotation_center_hold_forces.values()),0.)

    def test_weighted_wrench_preserves_force_and_moment(self):
        p=np.array(list(points().values()));center=polygon_centroid_3d(p)
        axis=np.array([1.,0.,0.]);force=np.array([.4,-.2,.1])
        original=allocate_rotation_wrench(p,center,axis,.04,force,100.)
        unit_weights=allocate_rotation_wrench(p,center,axis,.04,force,100.,weights=np.ones(5))
        np.testing.assert_allclose(unit_weights,original,atol=1e-12)
        spin,hold=allocate_rotation_wrench(p,center,axis,.04,force,100.,weights=[1.,1.,1.,1.,.05])
        np.testing.assert_allclose(spin.sum(axis=0),0.,atol=1e-12)
        np.testing.assert_allclose(np.cross(p-center,spin).sum(axis=0),.04*axis,atol=1e-12)
        np.testing.assert_allclose(hold.sum(axis=0),force,atol=1e-12)
        np.testing.assert_allclose(np.cross(p-center,hold).sum(axis=0),0.,atol=1e-12)
        pair=np.array([[0.,-.02,0.],[0.,.02,0.]])
        pair_axis=np.array([1.,1.,0.])/np.sqrt(2)
        pair_spin,pair_hold=allocate_rotation_wrench(pair,np.zeros(3),pair_axis,.04,force,100.,weights=[.2,1.])
        np.testing.assert_allclose(pair_spin.sum(axis=0),0.,atol=1e-12)
        self.assertAlmostEqual(np.cross(pair,pair_spin).sum(axis=0)@pair_axis,.04)
        np.testing.assert_allclose(pair_hold.sum(axis=0),force,atol=1e-12)
        self.assertAlmostEqual(np.cross(pair,pair_hold).sum(axis=0)@pair_axis,0.)
        for weights in [[],np.zeros(5),np.ones(4),[1.,1.,1.,1.,-1.],np.full(5,np.nan)]:
            self.assertIsNone(allocate_rotation_wrench(p,center,axis,.04,force,100.,weights=weights))

    def test_model_redistributes_limited_positive_rotation_and_latches_budget(self):
        from dg5f_grasp_control.poses import RIGHT_HAND_PRE_ROTATION_2_POSE
        from dg5f_grasp_control.kinematics import tip_jacobian
        from dg5f_grasp_control.hand_model import FINGER_JOINT_INDEX
        from dg5f_grasp_control.grasp_policy import BASE_JOINT_TAU_LIMIT
        from dg5f_grasp_control.ros_debug import build_grasp_debug_message
        from builtin_interfaces.msg import Time
        for direction in [-1.,1.]:
            c=GraspController(RuntimeConfig(hand_side="right",alpha1=7.),log=None)
            self.addCleanup(c.close)
            c.apply_pose_type(6,0.);c.apply_grasp_type(5,0.)
            q=RIGHT_HAND_PRE_ROTATION_2_POSE.copy();c.step(q,np.zeros(20),0.)
            ordinary=c.last_regular_policy_result
            self.assertTrue(c.prepare_relative_rotation(direction*np.deg2rad(15),.01,ellipse=True))
            p=np.array([ordinary.fingertip_positions[i] for i in range(1,6)])
            base=np.array([ordinary.total_forces[i] for i in range(1,6)])
            js=np.array([tip_jacobian(q,i) for i in range(1,6)])
            limits=np.full((5,4),c.cfg.groped_tau_limit)
            for f in range(1,6):
                for k,idx in enumerate(FINGER_JOINT_INDEX[f]):
                    limits[f-1,k]=min(limits[f-1,k],BASE_JOINT_TAU_LIMIT.get(idx,c.cfg.groped_tau_limit))
            load=1.+c.cfg.pose2_rotation_alpha_gain_slope*max(0.,c.cfg.alpha1/c.cfg.relative_rotation_alpha1_reference-1.)
            target=direction*5*c.cfg.ellipse_rotation_kp*load*np.deg2rad(15)
            raw,_=allocate_rotation_wrench(p,c.grasp_position_reference,c.relative_rotation_axis,target,np.zeros(3),10.)
            old=prioritize_hold_forces(base,np.zeros((5,3)),raw,js,limits,10.)
            spin=c._calc_relative_rotation_forces(ordinary.fingertip_positions,.51,np.zeros(20),base_forces=ordinary.total_forces)
            f=np.array([spin[i] for i in range(1,6)])
            hold=np.array([c.rotation_center_hold_forces[i] for i in range(1,6)])
            tau=np.einsum("nij,ni->nj",js,base+hold+f)
            self.assertTrue(np.all(np.abs(tau)<=limits+1e-9))
            self.assertLessEqual(np.linalg.norm(f+hold,axis=1).max(),10.+1e-9)
            np.testing.assert_allclose(f.sum(axis=0),0.,atol=1e-9)
            moment=np.cross(p-c.grasp_position_reference,f).sum(axis=0)
            np.testing.assert_allclose(moment,c.relative_rotation_command_moment*c.relative_rotation_axis,atol=1e-9)
            if direction>0:
                self.assertLess(old[2],.5)
                self.assertGreater(c.grasp_position_rotation_scale,.9)
                self.assertGreater(abs(c.relative_rotation_command_moment),abs(target*old[2])*2)
                self.assertEqual(c.rotation_redistributed_finger,5)
                self.assertGreater(np.linalg.norm(f[4]),0.)  # Fifth finger is not removed.
                self.assertEqual(c.use_fingers,[1,2,3,4,5])
            else:
                self.assertEqual(c.grasp_position_rotation_scale,1.)
                np.testing.assert_allclose(f,old[0],atol=1e-9)
                self.assertIsNone(c.rotation_redistributed_finger)
            if direction>0:
                # Non-rigid/contradictory velocity must not make redistributed D active.
                c.relative_rotation_angular_velocity=1.
                c.rotation_fk_velocities=-f
                rejected=c._prioritize_rotation_wrench(base,np.zeros((5,3)),raw,p,js,limits)
                np.testing.assert_allclose(rejected[0],old[0],atol=1e-9)
                c.relative_rotation_phase="rotation_braking"
                braking=c._prioritize_rotation_wrench(base,np.zeros((5,3)),raw,p,js,limits)
                np.testing.assert_allclose(braking[0],old[0],atol=1e-9)
                c.relative_rotation_phase="rotating"
                c.relative_rotation_angular_velocity=0.
                c.rotation_fk_velocities=np.zeros((5,3))
            remembered=c.rotation_min_drive_budget
            c._calc_relative_rotation_forces(ordinary.fingertip_positions,1.03,np.zeros(20),base_forces=ordinary.total_forces)
            c._calc_relative_rotation_forces(ordinary.fingertip_positions,1.21,np.zeros(20),base_forces=ordinary.total_forces)
            self.assertEqual(c.relative_rotation_phase,"rotation_timeout")
            self.assertEqual(c.rotation_min_drive_budget,remembered)
            message=build_grasp_debug_message(controller=c,q=q,output=None,controller_torques=ordinary.tau,
                commanded_efforts=ordinary.tau,stamp=Time(),frame_id="link_base")
            self.assertAlmostEqual(message.grasp_position_rotation_scale,remembered)
            c.cancel_relative_rotation()
            self.assertIsNone(c.rotation_min_drive_budget)
            self.assertIsNone(c.rotation_redistributed_finger)

    def test_rotation_budget_names_joint_limiting_only_one_direction(self):
        c,p=self.controller()
        c._capture_grasp_position_reference(polygon_centroid_3d(np.array(list(p.values()))),0.)
        c.relative_rotation_phase="rotating"
        c.relative_rotation_axis=np.array([0.,0.,1.])
        j=np.column_stack((np.eye(3),np.zeros(3)))
        base={i:np.zeros(3) for i in p};base[5][0]=.4
        positive={i:np.array([.5 if i==5 else -.125,0.,0.]) for i in p}
        with patch("dg5f_grasp_control.grasp_controller.tip_jacobian",return_value=j), \
             patch.object(c,"_calc_relative_rotation_forces_base",return_value=positive):
            c._calc_relative_rotation_forces(p,.01,base_forces=base)
            self.assertAlmostEqual(c.grasp_position_rotation_scale,.2)
            self.assertIn("ROT_LIMIT joint_5_1",c.grasp_position_status)
        negative={i:-f for i,f in positive.items()}
        with patch("dg5f_grasp_control.grasp_controller.tip_jacobian",return_value=j), \
             patch.object(c,"_calc_relative_rotation_forces_base",return_value=negative):
            c._calc_relative_rotation_forces(p,.02,base_forces=base)
            self.assertEqual(c.grasp_position_rotation_scale,1.)
            self.assertNotIn("ROT_LIMIT",c.grasp_position_status)

    def test_priority_preserves_hold_and_obeys_torque_and_added_force_bounds(self):
        base=np.zeros((5,3));base[:,0]=.2
        hold=np.zeros((5,3));hold[:,0]=.4
        spin=np.zeros((5,3));spin[:,0]=1.
        j=np.zeros((5,3,4));j[:,:,:3]=np.eye(3)
        limits=np.full((5,4),.75)
        rot,h,rs,hs=prioritize_hold_forces(base,hold,spin,j,limits,1.)
        self.assertAlmostEqual(hs,1.)
        self.assertAlmostEqual(rs,.15)
        np.testing.assert_allclose(h,hold)
        tau=np.einsum("nij,ni->nj",j,base+h+rot)
        self.assertLessEqual(np.abs(tau).max(),.75+1e-12)
        self.assertLessEqual(np.linalg.norm(h+rot,axis=1).max(),1.+1e-12)
        rot,h,rs,hs=prioritize_hold_forces(base*10,hold,spin,j,limits,1.)
        self.assertEqual((rs,hs),(0.,0.))
        np.testing.assert_allclose(rot,0.);np.testing.assert_allclose(h,0.)
        self.assertIsNone(prioritize_hold_forces(base,hold,spin,j*np.nan,limits,1.))

    def test_priority_keeps_hold_wrench_and_scales_only_rotation(self):
        p=np.array(list(points().values()));center=polygon_centroid_3d(p)
        _,_,vt=np.linalg.svd(p-p.mean(axis=0));axis=vt[-1]
        spin,hold=allocate_rotation_wrench(p,center,axis,.05,np.array([.6,0.,0.]),100.)
        j=np.zeros((5,3,4));j[:,:,:3]=np.eye(3)
        rot,h,rs,hs=prioritize_hold_forces(np.zeros((5,3)),hold,spin,j,np.full((5,4),.2),.5)
        self.assertAlmostEqual(hs,1.)
        self.assertLess(rs,1.)
        np.testing.assert_allclose(h.sum(axis=0),[.6,0.,0.],atol=1e-12)
        np.testing.assert_allclose(rot.sum(axis=0),0.,atol=1e-12)
        np.testing.assert_allclose(np.cross(p-center,h+rot).sum(axis=0),rs*.05*axis,atol=1e-12)
        self.assertLessEqual(np.abs(np.einsum("nij,ni->nj",j,h+rot)).max(),.2+1e-12)

    def test_invalid_hold_config_fails_closed_without_recapturing_reference(self):
        c,p=self.controller(pose2_rotation_angle_period_sec=np.nan)
        c._capture_grasp_position_reference(polygon_centroid_3d(np.array(list(p.values()))),0.)
        result=c._calc_relative_rotation_forces(p,.1)
        self.assertTrue(c.grasp_position_fault)
        self.assertFalse(c.grasp_position_hold_active)
        np.testing.assert_allclose(list(result.values()),0.)
