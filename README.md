# Ball Estimation

오른손 DG5F-S로 구형 물체를 파지하고 연속 재파지 회전을 수행하는 최소 ROS 2 workspace입니다.
공 중심 샘플링은 controller 내부에서 처리하므로 Web UI와 rosbridge가 필요하지 않습니다.

## Build

```bash
cd /home/chu/ball_estimation
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

빌드와 동작 확인이 끝난 뒤 `build/`와 `log/`는 삭제해도 설치본 실행에 영향이 없습니다.

## Run

Controller, DG5F-S driver, 제어 패널을 한 번에 실행합니다.

```bash
cd /home/chu/ball_estimation
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch dg5f_grasp_control ball_control.launch.py
```

패널은 controller 토픽 연결을 확인한 뒤 버튼을 활성화합니다. `Esc` 키는 RELEASE와
같은 `grasp_type=-1` 명령을 전송합니다.

Controller를 이미 별도로 실행 중일 때만 패널 단독 실행을 사용합니다.

```bash
ros2 run dg5f_grasp_control ball_control_panel
```

다른 터미널에서 같은 workspace와 `ROS_DOMAIN_ID`를 설정한 뒤 명령을 보냅니다.

```bash
cd /home/chu/ball_estimation
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
```

### 1. Normal

연속 회전을 취소하고 기본 자세로 이동합니다.

```bash
ros2 topic pub --once /dg5f_grasp_control/right/pose_type \
  std_msgs/msg/Int32 "{data: 1}"
```

### 2. 5F Grasp

다섯 손가락으로 물체를 파지합니다.

```bash
ros2 topic pub --once /dg5f_grasp_control/right/grasp_type \
  std_msgs/msg/Int32 "{data: 5}"
```

### 3. Pre-rotation

일반 연속 회전을 위한 준비 자세입니다.

```bash
ros2 topic pub --once /dg5f_grasp_control/right/pose_type \
  std_msgs/msg/Int32 "{data: 5}"
```

### 4. Continuous Rotation

5지 파지 후 연속 회전을 시작합니다.

```bash
ros2 topic pub --once /dg5f_grasp_control/right/continuous_rotation_cmd \
  std_msgs/msg/Bool "{data: true}"
```

### Safety Release

```bash
ros2 topic pub --once /dg5f_grasp_control/right/grasp_type \
  std_msgs/msg/Int32 "{data: -1}"
```

Controller 종료 시에는 zero effort가 발행됩니다. 실제 하드웨어 시험 중에는 RELEASE 명령과
프로세스 종료 수단을 즉시 사용할 수 있게 유지하십시오.

## Runtime Source

- `src/real/dg5f_grasp_control`: 파지·공 추정·연속 회전 controller
- `src/vendor/dg5f_s_driver`: DG5F-S ROS 2 driver
- `src/vendor/dg5f_s_description`: 오른손 URDF와 mesh
- `src/vendor/dg_hardware`, `src/vendor/dg_tcp_comm`: hardware 통신
- `rb5_payload_gc_rotation_pub.py`: RB5 자세 기반 hand-frame 중력 방향 발행
