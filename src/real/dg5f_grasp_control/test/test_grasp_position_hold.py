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
        np.testing.assert_allclose(c.grasp_position_force,-180*shift,atol=1e-12)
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
        far={i:v+np.array([.04,0.,0.]) for i,v in p.items()}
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
        moved={i:v+np.array([.001,0.,0.]) for i,v in p.items()}
        result=replace(base,fingertip_positions=moved,cg=polygon_centroid_3d(np.array(list(moved.values()))))
        with patch.object(c.policy,"calc_grasp_tau",return_value=result):
            output=c.step(q,np.zeros(20),.1)
        self.assertTrue(c.grasp_position_hold_active)
        self.assertEqual(output.relative_rotation_control_mode,"grasp_centroid_hold")
        self.assertGreater(np.linalg.norm(sum(output.center_hold_forces.values())),.01)
        for i in moved:
            np.testing.assert_allclose(output.total_forces[i],base.total_forces[i]+output.center_hold_forces[i],atol=1e-12)
        np.testing.assert_allclose(output.grasp_tau,c.policy.calc_tau_from_total_forces(q,output.total_forces),atol=1e-12)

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
