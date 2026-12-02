#ros2 topic pub --once  /dg5f_grasp_control/right/rotation_matrix_cmd std_msgs/msg/Float64MultiArray "{data: [0.4695, 0.0, -0.8829, 0.0, 1.0, 0.0, 0.8829, 0.0, 0.4695]}"

import numpy as np

HAND_FRIC_COULOMB_SCALE = 0.7

temp = 1.1

HAND_FRIC_FC = np.array([
    0.01960758, 0.02365714, 0.03601446, 0.02148591,
    0.01329498, 0.02775467, 0.04305190, 0.02232790,
    0.03620720, 0.02029402, 0.03399841, 0.03115494,
    0.02860342, 0.02195292, 0.03828288, 0.02981830,
    0.02233388, 0.01593889, 0.03208451, 0.02652924,
], dtype=np.float64)

HAND_FRIC_B = np.array([
    0.09430760 * temp, 0.09199139 * temp, 0.09315150 * temp, 0.09022948 * temp,
    0.10378990 * temp, 0.09078315 * temp, 0.08800658 * temp, 0.09131011 * temp,
    0.09509403 * temp, 0.09863172 * temp, 0.09204688 * temp, 0.09335977 * temp,
    0.09645739 * temp, 0.09662044 * temp, 0.08869751 * temp, 0.09531121 * temp,
    0.09696898 * temp, 0.09501765 * temp, 0.09519648 * temp, 0.09343037 * temp,
], dtype=np.float64)
