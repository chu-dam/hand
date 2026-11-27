# dg5f_grasp_control

DG5F-S 오른손의 구형 물체 파지와 연속 재파지 회전을 위한 ROS 2 controller입니다.

운영 명령은 다음 네 가지입니다.

- `pose_type=1`: Normal
- `grasp_type=5`: 5F Grasp
- `pose_type=5`: Pre-rotation
- `continuous_rotation_cmd=true`: Continuous Rotation

공 중심은 controller의 fingertip kinematics 기반 `SphereEstimator`에서 직접 샘플링합니다.
Web UI, rosbridge, 별도 debug message package는 필요하지 않습니다.

비상 해제는 `grasp_type=-1`을 사용하며 노드 종료 시 zero effort가 발행됩니다.

DG5F-S driver, controller와 Tkinter 패널을 함께 실행합니다.

```bash
ros2 launch dg5f_grasp_control ball_control.launch.py
```
