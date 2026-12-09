import unittest
import numpy as np
from dg5f_grasp_control.ellipse_estimation import (
    RotationFrame, estimate_planar_cloud_rotation, planar_cloud_angular_velocity,
)

class PointCloudRotationTest(unittest.TestCase):
    def setUp(self):
        self.frame = RotationFrame(np.zeros(3), np.array([0.,1.,0.]), np.array([0.,0.,1.]), np.array([1.,0.,0.]))
        self.points = np.array([[.005,.04,.0],[-.004,.0,.03],[.008,-.03,.02],[-.003,-.02,-.035],[.002,.025,-.03]])

    def test_signed_rigid_rotation_translation_and_correspondence(self):
        for theta in [-.3, 0., .3]:
            c,s=np.cos(theta),np.sin(theta)
            r=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
            current=self.points@r.T+np.array([.01,-.02,.03])
            angle,rms=estimate_planar_cloud_rotation(self.points,current,self.frame)
            self.assertAlmostEqual(angle,theta,places=12)
            self.assertLess(rms,1e-12)
            angle2,rms2=estimate_planar_cloud_rotation(self.points[::-1],current[::-1],self.frame)
            self.assertAlmostEqual(angle2,angle,places=12)
            self.assertLess(rms2,1e-12)

    def test_residual_detects_out_of_plane_deformation(self):
        changed=self.points.copy(); changed[0,0]+=.01
        angle,rms=estimate_planar_cloud_rotation(self.points,changed,self.frame)
        self.assertAlmostEqual(angle,0.,places=12)
        self.assertAlmostEqual(rms,.004,places=12)

    def test_velocity_removes_translation_and_recovers_rigid_rate(self):
        for omega in [-.5,0.,.5]:
            velocities=omega*np.cross(self.frame.normal,self.points)+np.array([.01,.02,-.03])
            self.assertAlmostEqual(planar_cloud_angular_velocity(self.points,velocities,self.frame),omega,places=12)

    def test_degenerate_and_nonfinite_inputs(self):
        for points in [np.zeros((5,3)),np.full((5,3),np.nan),np.zeros((4,3))]:
            self.assertIsNone(estimate_planar_cloud_rotation(points,points,self.frame))
            self.assertIsNone(planar_cloud_angular_velocity(points,points,self.frame))
