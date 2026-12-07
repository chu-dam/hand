# DG5F-S Hand Grasp Control Workspace

DG5F-S 5-finger hand를 ROS 2에서 실행하고, 토픽 명령으로 grasp mode, pre-grasp pose, grasp force 계수, 상대 회전 목표, hand rotation matrix를 제어하기 위한 workspace입니다.

현재 구조에서는 실제 DG5F-S 제어와 MuJoCo simulation이 동일한 `GraspController`를 사용합니다. 따라서 centroid 계산, 손가락 선택, force distribution, 손가락 전환, enveloping grasp, 상대 회전 제어를 수정하면 real과 MuJoCo에 동일하게 반영됩니다.

주요 기능은 다음과 같습니다.

- 2~5손가락 groped grasp
- Jacobian transpose 기반 fingertip force control
- 4·5접촉점의 polygon area centroid 계산
- grasp 중 손가락 추가·제거 및 안정적인 조합 전환
- 비사용 손가락 PD 자세 유지
- `grasp_type=6`: Sequential Torque-Based Enveloping Grasp
- `grasp_type=7`: Pre-grasp 전용 바닥 카드 파지
- `grasp_type=1~5`: `Cv = Cg` 기반 force distribution과 현재 자세 기준 상대 회전 명령
- 실제 hand와 MuJoCo가 동일한 공통 제어 코어 사용

---

## Folder Structure

```text
hand/
├── README.md
├── rb5_850e_payload_1kg.xml
├── rb5_payload_gc_rotation_pub.py
├── web_ui/
│   ├── src/
│   ├── package.json
│   └── README.md
└── src/
    ├── real/
    │   ├── dg5f_grasp_interfaces/
    │   │   └── msg/
    │   │       └── GraspDebug.msg
    │   └── dg5f_grasp_control/
    │       ├── config/
    │       │   ├── grasp_real_common.yaml
    │       │   ├── grasp_real_left_gains.yaml
    │       │   └── grasp_real_right_gains.yaml
    │       ├── dg5f_grasp_control/
    │       │   ├── grasp_controller.py
    │       │   ├── grasp_real_node.py
    │       │   ├── grasp_policy.py
    │       │   ├── kinematics.py
    │       │   ├── mujoco_gravity.py
    │       │   ├── friction.py
    │       │   ├── friction_params_left.py
    │       │   ├── friction_params_right.py
    │       │   ├── kinematics_left.py
    │       │   ├── kinematics_right.py
    │       │   ├── poses.py
    │       │   ├── hand_model.py
    │       │   ├── control_utils.py
    │       │   ├── ros_debug.py
    │       │   └── config.py
    │       ├── launch/
    │       │   ├── grasp_real.launch.py
    │       │   ├── grasp_right_compensation.launch.py
    │       │   ├── grasp_with_effort.launch.py
    │       │   └── grasp_with_effort_right.launch.py
    │       ├── models/
    │       │   ├── dg5fs_left_w_mount.xml
    │       │   └── meshes/
    │       ├── package.xml
    │       └── setup.py
    ├── mujoco/
    │   ├── grasp_sim.py
    │   ├── dg5fs_left_w_mount.xml
    │   └── meshes/
    └── vendor/
        ├── dg5f_s_description/
        ├── dg5f_s_driver/
        ├── dg_hardware/
        └── dg_tcp_comm/
```

### 주요 파일 역할

| Path | Role |
| --- | --- |
| `src/real/dg5f_grasp_control/dg5f_grasp_control/grasp_controller.py` | real과 MuJoCo가 함께 사용하는 공통 grasp state machine 및 torque controller |
| `src/real/dg5f_grasp_control/dg5f_grasp_control/grasp_policy.py` | centroid, force direction, alpha distribution, rotation force, collision repel 계산 |
| `src/real/dg5f_grasp_control/dg5f_grasp_control/grasp_real_node.py` | 실제 hand의 ROS 2 JointState 수신, 보상 토크 계산, effort publish |
| `src/real/dg5f_grasp_control/dg5f_grasp_control/ros_debug.py` | 공통 제어 결과를 고정된 5손가락 `GraspDebug` 메시지로 변환 |
| `src/real/dg5f_grasp_interfaces/msg/GraspDebug.msg` | 웹/RViz/Foxglove 시각화를 위한 fingertip, centroid, force, torque 인터페이스 |
| `src/mujoco/grasp_sim.py` | MuJoCo model과 공통 `GraspController`를 연결하는 simulation adapter |
| `src/real/dg5f_grasp_control/config/grasp_real_common.yaml` | real과 MuJoCo가 공유하는 controller parameter |
| `src/vendor` | DG5F-S driver, description, hardware interface, TCP communication package |
| `web_ui` | rosbridge를 통해 JointState/GraspDebug를 시각화하고 고수준 명령을 보내는 React UI |
| `rb5_payload_gc_rotation_pub.py` | RB5 hand rotation matrix topic publisher |

---

## Shared Controller Architecture

real과 MuJoCo는 각각 별도의 grasp 알고리즘을 구현하지 않습니다.

```text
                    ┌─────────────────────────┐
                    │    GraspController      │
                    │                         │
                    │  - grasp state machine  │
                    │  - finger switching     │
                    │  - inactive-finger PD   │
                    │  - envelop grasp        │
                    │  - grasp type 7         │
                    └───────────┬─────────────┘
                                │
                    ┌───────────┴───────────┐
                    │                       │
          ┌─────────▼─────────┐   ┌────────▼─────────┐
          │ grasp_real_node.py│   │  grasp_sim.py    │
          │                   │   │                  │
          │ ROS JointState    │   │ MuJoCo qpos/qvel│
          │ gravity/friction  │   │ MuJoCo physics  │
          │ effort publisher  │   │ actuator torque │
          └───────────────────┘   └──────────────────┘
```

다음 제어 로직은 real과 MuJoCo에서 동일합니다.

- grasp type 및 pose type 상태 전환
- 사용 손가락 선택
- centroid 및 virtual centroid 계산
- `alpha` force distribution
- Jacobian transpose torque
- 비사용 손가락의 전체 pre-grasp 자세 유지
- pre-grasp 대기 손가락의 즉시 grasp torque 전환
- `1 ↔ 2` 전환 시 3손가락 경유
- `grasp_type=6` enveloping grasp
- `grasp_type=7` floor-card pickup state machine

단, 물리 환경은 서로 다릅니다.

| Item | Real hand | MuJoCo |
| --- | --- | --- |
| Joint state | 실제 `/joint_states` | MuJoCo `qpos`, `qvel` |
| Gravity compensation | `MujocoGravityCompensator` 결과를 effort에 추가 | MuJoCo `qfrc_bias` 사용 |
| Friction compensation | `calc_friction()` 적용 | 별도 friction compensation 미적용 |
| Contact | 실제 손과 물체 | MuJoCo collision/contact model |
| Command topics | 동일 | 동일 |

---
### Clean build

```bash
cd ~/hand
rm -rf build install log
colcon build --symlink-install
source install/setup.bash
```

제어 package만 다시 빌드하려면:

```bash
cd ~/hand
colcon build --symlink-install \
  --packages-select dg5f_grasp_interfaces dg5f_grasp_control
source install/setup.bash
```

설치된 공통 controller 경로 확인:

```bash
python3 - <<'PY'
import dg5f_grasp_control.grasp_controller as gc
import dg5f_grasp_control.grasp_real_node as rn

print("controller:", gc.__file__)
print("real node:", rn.__file__)
PY
```

---

## Run Real Hand

### Option 1. Driver와 grasp controller를 한 번에 실행

왼손:

```bash
cd ~/hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch dg5f_grasp_control grasp_with_effort.launch.py
```

오른손:

```bash
cd ~/hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch dg5f_grasp_control grasp_with_effort_right.launch.py
```

### Option 2. 왼손 Driver와 grasp controller를 따로 실행

Terminal 1: DG5F-S effort controller

```bash
cd ~/hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch dg5f_s_driver dg5f_s_left_effort_controller.launch.py
```

Terminal 2: grasp controller

```bash
cd ~/hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch dg5f_grasp_control grasp_real.launch.py
```

### 새 터미널에서 명령 전송

컨트롤러를 실행한 터미널은 그대로 두고 새 터미널에서 아래 블록을 실행합니다.
컨트롤러와 명령 전송 터미널의 `ROS_DOMAIN_ID`는 반드시 같아야 합니다.

```bash
cd ~/hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73

ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 3}"
```

---

## Run MuJoCo Simulation

MuJoCo simulation도 real과 동일한 `GraspController`와 `grasp_real_common.yaml`을 사용합니다.

```bash
cd ~/hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
python3 src/mujoco/grasp_sim.py
```

실행 후 real과 동일한 토픽으로 명령을 보낼 수 있습니다.

```bash
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 4}"
```

MuJoCo를 source tree에서 직접 실행하면 `src/real/dg5f_grasp_control`을 우선 import하므로, controller 코드를 수정한 뒤 package를 다시 설치하지 않아도 source code가 사용됩니다. 다만 real 실행 전에는 `colcon build`와 `source install/setup.bash`를 수행하는 것을 권장합니다.

> real hand와 MuJoCo를 동시에 실행하면 두 노드가 같은 command topic을 구독합니다. 한쪽만 제어하려면 별도의 ROS domain 또는 topic namespace를 사용하십시오.

---

## Topics

| Purpose | Left | Right | Type |
| --- | --- | --- | --- |
| Grasp mode | `/grasp_type` | `/dg5f_grasp_control/right/grasp_type` | `std_msgs/msg/Int32` |
| Pose | `/pose_type` | `/dg5f_grasp_control/right/pose_type` | `std_msgs/msg/Int32` |
| Alpha1 | `/dg5f_grasp_control/alpha1_cmd` | `/dg5f_grasp_control/right/alpha1_cmd` | `std_msgs/msg/Float64` |
| Translation | `/dg5f_grasp_control/relative_translation_cmd` | `/dg5f_grasp_control/right/relative_translation_cmd` | `geometry_msgs/msg/Vector3Stamped` |
| Relative rotation | `/dg5f_grasp_control/relative_rotation_deg_cmd` | `/dg5f_grasp_control/right/relative_rotation_deg_cmd` | `std_msgs/msg/Float64` |
| Continuous rotation | `/dg5f_grasp_control/continuous_rotation_cmd` | `/dg5f_grasp_control/right/continuous_rotation_cmd` | `std_msgs/msg/Bool` |
| Rotation matrix | `/dg5f_grasp_control/rotation_matrix_cmd` | `/dg5f_grasp_control/right/rotation_matrix_cmd` | `std_msgs/msg/Float64MultiArray` |
| Teaching mode | `/dg5f_grasp_control/teaching_mode` | `/dg5f_grasp_control/right/teaching_mode` | `std_msgs/msg/Bool` |
| Joint state | `/dg5f_s_left/joint_states` | `/dg5f_s_right/joint_states` | `sensor_msgs/msg/JointState` |
| Effort command | `/dg5f_s_left/effort_controller/commands` | `/dg5f_s_right/effort_controller/commands` | `std_msgs/msg/Float64MultiArray` |
| Debug | `/dg5f_grasp_control/debug` | `/dg5f_grasp_control/right/debug` | `dg5f_grasp_interfaces/msg/GraspDebug` |

기존 `/dg5f_grasp_control/finger_count_cmd` 대신 `/grasp_type`을 사용합니다.
오른손에는 연속 회전 준비용 `pose_type=5` (`Pre-rotation`)와 전용 자세에
`Kp=1.0`, `Kd=5.0`을 사용하는 `pose_type=6`
(`Pre-rotation 2`)가 있습니다. 왼손 pose type은 기존 `1~4`를
사용합니다. 오른손 Pre-rotation 상태에서
`continuous_rotation_cmd=true`를 보내면 `5F grasp → -10° rotation →
index/middle/ring/pinky 순차 release/regrasp`를 반복하고, `false`로 중지합니다.
Blind 연속 회전은 구 지름·중심 추정을 사용하지 않습니다. 첫 5F 파지가 안정되면
그 관절 자세를 저장하고 중지 해제로 진행하며, 이후 재파지 완료 시 다음 해제 단계로
바로 넘어갑니다. 구 추정 대기, 구 중심 높이 기반 IK 보정과
구 중심 높이 범위에 따른 자동 종료는 제거했습니다. 검지·중지·약지 재파지 J1은
PCA 중심에서 세 가상 접촉점까지의 최소 3D 거리를 이용해 크기별로 조절합니다.
대체 지름 55~75 mm를 8~19°로 보간하고 범위 밖에서는 끝값으로 제한합니다.
9 mm 팁 보정은 가상 접촉점에 이미 포함되어 다시 빼지 않습니다. 초기/최종 5F에서
저장한 값을 다음 최종 추정까지 유지하며 기존 방향별 비율을 사용합니다.
유효한 크기가 없으면 `blind_finger_j1_release_deg=19°`를 사용합니다.
PCA 타원 시각화와 Rotation 버튼의 타원 기준 회전은 그대로 사용합니다.
최초 안정된 5F 관절값은 복사해 저장합니다. 새끼 해제 목표는 떼기 직전 J1에서
`blind_pinky_release_deg=7°`를 빼고, J2~J4는 Pre-rotation 자세(pose type 5)의
값을 사용합니다. 관절 제한으로 목표를 제한한 뒤 기존 joint PD로 이동하고,
3F 회전·정렬 동안 유지합니다. 이전 10 mm 이격 IK와 PCA 중심에 따른 해제 조건은
사용하지 않습니다. 5F 복귀 시 새끼의 해제 PD를 해제하고 기존 Jacobian-transpose
파지 제어로 다시 잡습니다. 이후 5개 slope 안정화 조건은 그대로 유지합니다.
구 관련 필드를 제거한 `GraspDebug` 메시지를 사용하므로 변경 후 ROS 제어 노드와
rosbridge를 재시작하고 웹 UI를 새로고침해야 합니다.

---

## Debug Visualization Topic

real hand와 MuJoCo adapter는 제어기에서 실제로 계산한 Cartesian force와
controller 상태를 다음 topic으로 발행합니다.

```text
/dg5f_grasp_control/debug
```

기본 발행 주기는 `20 Hz`이며 모든 위치와 Cartesian force는
`header.frame_id=link_base` 좌표계입니다. 손가락 기반 배열은 항상
`finger_ids=[1, 2, 3, 4, 5]` 순서와 길이 5를 사용합니다. 비활성 손가락의
`alpha`와 force는 `0`입니다.

주요 필드는 다음과 같습니다.

- 5개 fingertip position
- geometric centroid `Cg`와 virtual centroid `Cv`
- 상대 회전 목표/접촉점 추정 현재각/남은각/각속도/회전 모멘트,
  엄지 pivot, 제어 mode와 phase
- 상대 병진 시작/목표 centroid, 명령 변위, 남은 오차와 phase
- 손가락별 3축 Translation 힘과 `JᵢᵀFtranslation,i`의 20관절 토크
- 비사용 손가락 회피 활성 상태와 추종 관절 목표 offset
- 손가락별 `alpha`
- grasp, rotation, center-hold, collision, total force
- 일반 파지 토크 대비 최종 계층 제어의 20관절 차이 `translation_torques`
- 보상 전 controller torque와 제한 적용 후 최종 commanded effort
- 현재 grasp type, pose type, teaching mode, controller state/phase

확인 명령:

```bash
ros2 interface show dg5f_grasp_interfaces/msg/GraspDebug
ros2 topic echo /dg5f_grasp_control/debug --once
ros2 topic hz /dg5f_grasp_control/debug
```

오른손 debug는 `/dg5f_grasp_control/right/debug`를 사용합니다.

`debug_publish_hz`를 `0` 이하로 설정하면 debug 발행을 비활성화합니다.
Pose, Teaching, Envelop mode는 joint-space 제어이므로 Cartesian force 배열이
0인 것이 정상입니다.

---

## Web Control UI

`web_ui`에는 선택한 손의 `dg5fs_left.urdf` 또는 `dg5fs_right.urdf`와 CAD mesh를
JointState 20축으로 구동하는 3D hand, 고정된 월드 X/Y/Z 축, GraspDebug의 fingertip·centroid·계산 force
overlay, 월드 X/Y/Z 힘 이력 그래프와 시간 초기화, 그리고 Teaching, Pose, Grasp,
상대 회전 목표, Alpha1, rotation matrix 명령을 전송하는 React UI가 있습니다.
파지 후 활성화되는 `04 Translation`에서 원하는 이동량(mm)과
`±X/±Y/±Z` World 방향을 선택할 수 있습니다. 상대 목표를 ROS로 전달하면
명령 순간 각 fingertip 위치에 상대 변위를 더해 목표를 저장합니다. 각 손가락은
활성 손가락 수로 정규화한 3-D 위치 오차 PD 힘과 기존 파지력을 합친 뒤
`Ji.T`로 관절 토크를 계산합니다.
목표는 0.7초 smoothstep으로 전환되고 Cartesian 힘 제한이 적용됩니다.

UI의 `Translation torque max`에서는 병진 제어 토크의 최대 절댓값을 확인할 수
있습니다. 힘 그래프의
`total_forces`는 센서 측정값이 아니라 Cartesian policy의 명령 힘입니다. 상대 회전
중에는 고정 목표 좌표 오차로 계산한 `Fr,i`와 기존 파지력 `Fg,i`의 합을 표시합니다.
최초 하드웨어 시험은 반드시 `1 mm`로
시작하고 RELEASE를 즉시 누를 수 있게 준비하십시오. Node.js 24 LTS와 rosbridge 설치 후
다음 순서로 실행합니다.

rosbridge, 웹 UI, 왼손/오른손 컨트롤러 실행 API를 한꺼번에 실행하려면:

```bash
cd ~/hand
export ROS_DOMAIN_ID=73
./start_web.sh
```

`9090 포트가 이미 사용 중`이라고 나오면 이전 rosbridge가 남아 있는지 먼저
확인합니다.

```bash
ss -ltnp 'sport = :9090'
pgrep -af 'rosbridge|ros2 launch rosbridge'
```

출력된 `ros2 launch rosbridge_server ...` 프로세스의 PGID를 확인해 프로세스
그룹을 종료합니다. 예를 들어 PID/PGID가 `34769`인 경우:

```bash
ps -o pid,pgid,cmd -p 34769
kill -INT -- -34769
sleep 1

cd ~/hand
./start_web.sh
```

`34769`는 예시이므로 실제 출력의 PGID로 바꿔야 합니다. 가능하면 기존
`start_web.sh` 터미널에서 `Ctrl+C`로 종료하는 것이 우선입니다.

기본 ROS domain은 `73`입니다. 스크립트는 중복 포트를 검사하고 준비 상태를
기다린 뒤 실행합니다. 웹의 `LEFT HAND` 또는 `RIGHT HAND`에서 `ACTIVATE`를
누르면 해당 effort controller와 grasp controller가 실행됩니다. 다른 손을
활성화하면 기존 손은 먼저 안전 종료됩니다. `Ctrl+C`는 UI에서 실행한 손
컨트롤러, rosbridge, 웹 UI를 모두 종료합니다.

```bash
sudo apt update
sudo apt install ros-humble-rosbridge-suite
```

Terminal 1 — hand controller 실행 후 rosbridge:

```bash
source /opt/ros/humble/setup.bash
source ~/hand/install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch rosbridge_server rosbridge_websocket_launch.xml
```

Terminal 2 — UI:

```bash
cd ~/hand/web_ui
npm ci
npm run dev
```

같은 PC의 브라우저에서 `http://127.0.0.1:8080`을 엽니다. 다른 PC에서 접속할
때만 `npm run dev:lan`을 사용하십시오. UI 명령은 rosbridge 연결뿐 아니라 최근
1초 이내의 JointState와 GraspDebug가 모두 확인되어야 활성화됩니다.

설치, 원격 접속, 안전 조건 및 troubleshooting은
[`web_ui/README.md`](web_ui/README.md)를 참고하십시오.

---

### Current-grasp local surface estimate (UI experiment)

The 3D scene shows a blue translucent local surface patch with contour lines,
using the current PCA ellipse plane/normal and ellipse aspect ratio. It spans
only observed normal heights with open ends, not the full object.
`HIDE SURFACE` / `SHOW SURFACE` toggles the overlay. The patch updates live
during valid 5F grasps and hides without a finite model. The separate preview
has height exaggeration fixed at 10× and a taper exaggeration slider (1–20×,
default 5×). Exaggeration affects this isolated display only.

The restored in/out badge and control feedback instead use the final cached
**local-X circular-model slope**, with target 0.0. Preview and feedback remain
different models as at the requested restore point. The later PCA area-feedback
experiment and the pre-middle estimation gate have been removed.

The scene panel fits five virtual contact points derived from the current FK
fingertips once each. It no longer
requires reference capture or a before/after height change. All five fingers
must be active in a live `GROPED_GRASP` with `link_base` coordinates.

The existing PCA center is computed from the unmodified FK points. For this
experiment only, the thumb origin is extended 5 mm along its terminal-link
direction, calculated from its four encoder angles and the hand-specific FK.
Each origin is then moved 9 mm toward that PCA center to form a virtual contact.
The local surface fit uses these virtual contacts. Small markers show their
positions; triangle meshes are not displayed.
The original PCA ellipse, motor-control FK and grasp/rotation control are unchanged.
Missing thumb angles/PCA or a center within 9 mm of an origin disables the
virtual-contact estimate rather than reusing raw points.

The local model is `(y-cy)^2 + (z-cz)^2 = r0^2 + k*(x-x0)` with hand-local X
as height. Four parameters (YZ center, reference squared radius and squared-radius
slope) are fitted by scaled QR least squares. The radius slope at the mean X
position is `k/(2*r0)`. The raw model sign is not a reliable
regrasp recommendation. An untapered elliptical cylinder can produce the same
five points as a tapered circular envelope, even with zero residual. This
counterexample is covered by the model tests. The fit does not locate an
object center or a global maximum section.

The scene displays only `out` when the fitted radius slope is below 0.0
mm/mm, or `in` when it is at least 0.0. This is the user-selected display rule,
not the raw slope sign. The badge initially shows a stable estimate from the
first 5F grasp, plus its signed IK target offset in mm. During an idle 5F grasp,
five stable samples are collected once the joints stop; when a blind sequence
starts directly from pre-grasp, its existing initial-settle capture can supply
the initial estimate without an additional transition wait. It retains that
result during partial grasps and the next sampling window until a new final
estimate is accepted. Per-finger IK applied displacements remain in backend
debug data but are not shown in the badge. The displayed offset is a requested
IK endpoint displacement, not measured object motion. It stays hidden until
an initial estimate is available or when disconnected. Stopping clears the
estimate; an idle stable 5F grasp can subsequently acquire a new initial value.
The detailed metrics table and sample-download
button are removed. Triangle meshes are hidden.

The estimator still withholds its internal model direction for insufficient
height span, poorly conditioned layouts, invalid radii, one-sided contacts,
excessive residual or insufficient radius change. As in the previous wider-side
row, the badge and feedback use the finite slope, including fits whose internal
model direction is withheld. The fit remains a heuristic.

This is a circular-section, X-parallel-centerline approximation of the
virtual-contact envelope. Tilt, elliptical sections, rolling and unknown fingertip
contact offsets can bias the estimate. No spherical-center estimator is used.
The fit uses five unique virtual contacts, not six independent triangle samples.

### Slope-based blind regrasp X feedback

The index/middle/ring release J1 angle also uses the cached virtual-contact
size. Let `r` be the shortest 3D distance from the PCA center to these three
virtual contacts. At the default upper angle of 19°, the degree formula is
`clip(1.1*r_mm - 22.25, 8, 19)`, equivalent to diameter 55..75 mm → 8..19°.
Implementation compares squared distances before taking a single square root
and caches the angle, so individual finger releases only read the result.
The 9 mm tip offset is already in the virtual contacts and is not subtracted
again. Initial and accepted post-pinky 5F captures update it; intermediate
grasps leave it frozen. Missing geometry falls back to the configured J1 angle.
Existing forward/reverse signs, ring-forward 0.6 and index-reverse 0.7 ratios,
other joint release angles, thumb targets and pinky release IK are preserved.

At the existing settled 5F capture points, the controller calculates the PCA
center, the 5 mm thumb extension, 9 mm virtual-contact offsets and radius slope.
Before the first final estimate it caches those captures as before. Once a
final five-sample estimate exists, intermediate captures only refresh the
pinky/PCA center; they do not overwrite the final feedback slope or offset.
Invalid samples clear the new sampling window and block advancement, while the
previous final estimate remains displayed. Stopping clears the final estimate.

With `e = slope - 0.0`, the requested offset is `15*e` mm when e is positive
and `17*e` mm otherwise, clipped to ±4 mm. For example, slopes +0.10 and -0.10
request +1.50 mm and −1.70 mm respectively. Feedback is enabled by default;
`surface_feedback_enabled` and the adjacent `surface_feedback_*` parameters in
the common YAML control the gains, target and maximum offset.

Only after 3F rotation/alignment and pinky regrasp back to 5F, the controller
waits for five consecutive finite slopes, sampled at 50 ms intervals by default
(`surface_feedback_sample_sec`). Every value must be within ±0.006 of their
mean. Unstable windows keep sliding, invalid data or a long sampling gap resets
the window, and the ordinary motion timeout cannot bypass this condition.
The accepted mean becomes the cached slope and correction for the next stage.
Initial grasp and other regrasp stages retain their original completion rules.

The correction reuses the former sphere-X release IK sites for index/ring and
thumb: add the offset to the nominal release endpoint's hand-local X, then run
bounded IK and let the existing inactive-finger joint PD consume the target.
Thumb J1 is fixed. Unreachable offsets are reduced, and failed IK keeps the
nominal target. IK tolerance is smaller than sub-mm requests. Middle/pinky
release, rotation targets and ordinary grasp torques retain their existing paths.
The former application conditions are preserved: no tactile-feedback sequence,
and reverse direction or an established first-forward-cycle base pose. Thus the
first forward cycle establishes its base without this correction.

`[SURFACE_X_CAPTURE]` logs the slope and requested mm; `[SURFACE_X_REGRASP]` logs
requested versus actual FK endpoint displacement and IK status per finger.
`GraspDebug` publishes the cached slope, offset, applied offsets and IK status.
The actual object displacement is not measured by these values. Rebuild the
ROS interfaces and controller, restart the controller/rosbridge, and refresh
the UI after installing this change.

## 1. Grasp Type Command

사용할 손가락 조합 또는 특수 grasp mode를 지정합니다.

| Value | Meaning | Active fingers |
| ---: | --- | --- |
| `-1` | Normal pose | 없음 |
| `0` | 선택된 pre-grasp pose | 없음 |
| `1` | Two-finger grasp | 엄지 + 검지 |
| `2` | Two-finger grasp | 엄지 + 중지 |
| `3` | Three-finger groped grasp | 엄지 + 검지 + 중지 |
| `4` | Four-finger groped grasp | 엄지 + 검지 + 중지 + 약지 |
| `5` | Five-finger groped grasp | 엄지 + 검지 + 중지 + 약지 + 새끼 |
| `6` | Sequential Torque-Based Enveloping Grasp | 5손가락 특수 시퀀스 |
| `7` | Floor-card pinch | 엄지·검지 핀칭 후 검지 끝 관절 80° PD |

예시:

```bash
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: -1}"
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 0}"
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 3}"
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 5}"
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 6}"
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 7}"
```

### 일반 동작

- 처음 실행하면 normal pose 상태에서 시작합니다.
- `-1`을 보내면 normal pose로 이동합니다.
- `0`을 보내면 현재 선택된 pre-grasp pose로 이동합니다.
- `1~5`를 보내면 지정된 손가락 조합으로 groped grasp를 수행합니다.
- 파지 중 다른 grasp type이 들어오면 전체를 먼저 풀지 않고 손가락 조합을 전환합니다.
- `1 → 2`, `2 → 1` 전환은 안정성을 위해 내부적으로 grasp type 3을 거칩니다.
- 비사용 손가락은 이미 현재 pre-grasp pose에서 대기하므로, 추가 명령 시 별도의
  PD 준비 지연 없이 즉시 grasp torque 제어에 포함됩니다.

### 비사용 손가락 자세

일반 groped grasp에서 사용하지 않는 손가락은 PD로 다음 자세를 유지합니다.

- 선택된 `HAND_PRE_GRASP_POSE` 또는 `HAND_COMPACT_PRE_GRASP_POSE`에서 해당
  손가락의 관절 4개 목표를 모두 사용합니다.
- 따라서 비사용 손가락은 펴지지 않고, 물체를 잡기 직전 자세로 대기합니다.

### 비사용 손가락 충돌 회피

일반 `grasp_type=1~5`에서는 `검지 J1 → 중지 J1 → 약지 J1 → 새끼 J2`의
인접 관절값만 비교합니다. 사용 손가락과 비사용 손가락의 값이 가까워지다가
`2°` 이내에서 가까워지거나 서로 교차하면 그 순간의 관절 간격을 저장합니다. 이후
비사용 손가락은 인접 손가락과 같은 관절 변화량 및 속도를 PD로 추종합니다.
이미 추종 중인 비사용 손가락도 다음 비사용 손가락의 기준이 되므로
`중지 → 약지 → 새끼`처럼 회피가 연쇄됩니다. 이때 하위 손가락은 앞 손가락의
실제 응답을 기다리지 않고 전파된 명령 목표를 사용하므로 같은 제어 주기에
회피를 시작합니다.

기준 손가락이 원래 접근 방향의 반대로 대기각에서 `2°` 이상 멀어지면 추종을
즉시 해제하며, 회피 손가락의 남은 pre-grasp 복귀는 일반 자세유지 PD가
완료합니다. 관절 한계에는
`0.03 rad` 여유를 두며, 전용 PD 기본값은 `Kp=0.5`, `Kd=0.10`, torque limit
`0.25 N·m`입니다. `ENV`에는 적용하지 않습니다. 허용오차와 해제 여유각은
`inactive_collision_joint_match_tolerance_rad` 및
`inactive_collision_joint_release_margin_rad`에서 조정할 수 있습니다.

`GraspDebug`의 `inactive_collision_avoidance_offsets_rad`와
`inactive_collision_avoidance_active`로 추종 상태를 확인할 수 있습니다.

---

## 2. Pose Type Command

normal pose와 세 종류의 pre-grasp pose를 선택합니다.

| Value | Meaning |
| ---: | --- |
| `1` | `HAND_NORMAL_POSE` (평소 자세)|
| `2` | 기본 `HAND_PRE_GRASP_POSE` (큰 물체 잡기 전)|
| `3` | `HAND_COMPACT_PRE_GRASP_POSE` (작은 물체 잡기 전)|
| `4` | `HAND_CARD_PRE_GRASP_POSE` (카드 잡기 전)|

예시:

```bash
ros2 topic pub --once /pose_type std_msgs/msg/Int32 "{data: 1}"
ros2 topic pub --once /pose_type std_msgs/msg/Int32 "{data: 2}"
ros2 topic pub --once /pose_type std_msgs/msg/Int32 "{data: 3}"
ros2 topic pub --once /pose_type std_msgs/msg/Int32 "{data: 4}"
```

`pose_type=2`, `3`, 또는 `4`를 보내면 즉시 해당 pre-grasp 자세로 이동하며, 이후
`grasp_type=0`을 보내도 마지막으로 선택된 pre-grasp 자세를 사용합니다. 일반
파지 중인 비사용 손가락도 마지막으로 선택된 pre-grasp pose를 계속 유지합니다.

---

## 3. Groped Grasp Control

### Geometric centroid

접촉점 개수에 따라 centroid를 다음과 같이 계산합니다.

- 2접촉점: 두 점의 중점
- 3접촉점: 삼각형 꼭짓점 평균
- 4·5접촉점: 3차원 fingertip 위치를 best-fit plane으로 투영한 뒤 polygon signed-area centroid 계산


### Virtual centroid policy

일반 `grasp_type=1~5`는 손가락 수와 관계없이 항상 `Cv = Cg`를 사용합니다.

### Force distribution

교수님과 확인한 corrected interpretation을 반영하여, 일반
`grasp_type=1~5`는 centroid와의 거리에 **비례**하는 nominal force
coefficient를 사용합니다. Finger ID `1`은 엄지이며, UI와
`/dg5f_grasp_control/alpha1_cmd`의 `alpha1`은 항상 엄지 force magnitude입니다.

```text
d_i       = ||Cg - P_i||
alpha_thumb = alpha1
alpha_i     = alpha1 × d_i / d_thumb
fhat_i      = (Cg - P_i) / d_i
```

- 2F: `Cg`가 두 접촉점의 중점이므로 두 손가락의 alpha가 같습니다.
- 3F: `Cg = (P1 + P2 + P3) / 3`이므로 위 거리 비례식이
  `Σ(alpha_i × fhat_i) = 0`을 직접 만족합니다.
- 4F·5F: polygon signed-area centroid는 일반적으로 꼭지점의 산술평균과
  다르므로 nominal 거리 비례값만으로는 합력 0이 보장되지 않습니다.
  엄지 `alpha1`을 고정한 채, nominal 분포와 가장 가까운 비음수 3차원
  force-balance 해를 계산해 나머지 alpha를 보정합니다.

```text
Σ (alpha_i × fhat_i) ≈ 0,  alpha_i >= 0
```

`rotation_force_balance_max_alpha_ratio`는 3F~5F에서 다른 손가락 alpha가
엄지 `alpha1` 대비 과도하게 커지지 않도록 제한합니다. 제한을 넘거나 비음수
평형 해를 찾지 못하면 legacy 계산으로 전환하지 않습니다. 마지막으로 검증된
평형 Cartesian force를 현재 Jacobian으로 다시 매핑하면서
`force_balance_error_ramp_sec` 동안 0까지 낮춘 뒤 0을 유지하고, Debug phase를
`force_balance_error`로 고정합니다. 손 형상을 확인한 후 grasp type을 다시
선택해야 새 평형 계산을 시작합니다.

위 합력 0 조건은 일반 grasp의 계산값 기준입니다. 새 손가락은 비사용 상태에서
이미 pre-grasp 자세를 유지하고 있으므로 별도의 PD 준비나 force blend 없이 즉시
새 force-balance 계산에 포함됩니다. `2F-I ↔ 2F-M` 전환 중에는 안정성을 위해
3F를 0.5초 거치며, 이 구간에는 상대 회전 명령이 잠깁니다.

### Relative rotation command

Rotation 버튼과 real/simulation 각도 topic은 2F-I/2F-M, 3F, 4F, 5F 파지를 지원합니다.
`/dg5f_grasp_control/relative_rotation_deg_cmd`에 `std_msgs/msg/Float64`로 signed degree를
보내며, 기본 제한은 ±45°입니다. 양수는 hand +X 쪽을 향하는 UV 법선의 right-hand-rule 방향입니다.
정상 force-balance cycle 이후 명령할 수 있으며, 손가락 구성 전환 중에는 잠깁니다.

5F는 명령 시 FK 끝점과 반지름 5 mm를 반영한 PCA 타원 중심/UV 평면을,
3F/4F는 파지 중심과 접촉 평면을, 2F는 중점과 설정된 법선을 기준으로 고정합니다.
회전각은 시작 UV 평면에 투영한 엄지→중지 벡터로 추정하고, 중지가 없으면 검지를 사용합니다.

회전 추가력은 합력 0을 만족하도록 재배분합니다. 회전으로 인한 손끝 평균 위치의
이동을 제외한 **FK 파지 기준점의 병진 오차**에는 제한된 PD 보정력을 추가합니다.
`ellipse_rotation_center_kp=80 N/m`, `ellipse_rotation_center_kd=2 N s/m`,
`ellipse_rotation_center_force_limit=2 N`가 기본값입니다. 회전력과 보정력을 합한
각 손끝 힘이 `relative_rotation_force_limit`를 넘으면 전체를 같은 비율로 줄입니다.
2F는 모든 모멘트 축을 독립적으로 제어할 수 없으므로 합력과 명령 축 모멘트를 우선합니다.

손끝 추정각 오차가 기본 ±1° 이내에 들어오거나 timeout/오류가 발생하면
회전력과 위치 보정력을 제거하고 기본 파지력을 유지합니다. 위치 이탈이
`relative_rotation_position_error_limit_m`(기본 25 mm)를 넘으면 오류로 종료합니다.
명령 종료 후에도 시작 후 1.5초 관측 창 안에서는 각도 관측을 계속하며, 회전력을 다시 켜지 않습니다.

이 위치 피드백은 실제 물체 중심 센서가 아닙니다. 구름·미끄럼·접촉 변화로 오차가
생길 수 있고, 관절 토크 포화 이후의 실제 합력/모멘트나 중심 고정은 보장되지 않습니다.
기존 엄지 pivot 기반 Cartesian PD는 내부 legacy 호출에만 남아 있습니다.
상세 식과 조건은 [real controller README](src/real/dg5f_grasp_control/README.md#relative-rotation-command)를 참고하십시오.

### Fingertip collision repel (중지<->약지<->새끼 간 충돌 방지용)

현재 collision repel은 다음 fingertip pair에 적용됩니다.

```text
중지 ↔ 약지
약지 ↔ 새끼
```

이는 STL 전체 링크 충돌 제어가 아니라 fingertip 사이 거리가 `min_tip_distance`보다 작아지는 것을 줄이기 위한 추가 force입니다.

```yaml
min_tip_distance: 0.018
collision_repel_gain: 100.0
collision_repel_limit: 0.8
```

---

## 4. Enveloping Grasp

`grasp_type=6`은 검지, 중지, 약지, 새끼와 엄지를 시간 순서대로 닫아 물체를 감싸 쥐는 mode입니다.

```bash
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 6}"
```

`grasp_type=6`이 시작될 때의 전체 관절 위치를 hold pose로 저장합니다.

- 검지·중지·약지·새끼의 첫 번째 관절과 새끼의 두 번째 관절:
  시작 위치를 PD로 유지
- 엄지 첫 번째·두 번째 관절: 시작 위치를 PD로 유지
- torque가 활성화되지 않은 나머지 관절도 시작 위치를 PD로 유지

토크 시작 순서는 다음과 같습니다.

```text
t = 0
→ 검지/중지/약지의 2번째 관절 torque 시작
→ 새끼의 3번째 관절 torque 시작

t = envelop_joint_delay
→ 검지/중지/약지의 3번째 관절 torque 시작
→ 새끼의 4번째 관절 torque 시작
→ 엄지 3번째 관절 torque 시작

t = envelop_joint_delay × 2
→ 검지/중지/약지의 4번째 관절 torque 시작
→ 엄지 4번째 관절 torque 시작
```

Active joint torque는 다음과 같이 계산됩니다.

```text
torque = min(alpha1 × envelop_tau_scale, groped_tau_limit)
```

기본 설정:

```yaml
envelop_tau_scale: 0.025
envelop_joint_delay: 0.20
envelop_non_thumb_tau_sign: 1.0
envelop_thumb_tau_sign: -1.0
```

| Parameter | Meaning |
| --- | --- |
| `envelop_tau_scale` | `alpha1`에 곱하는 envelop joint torque coefficient |
| `envelop_joint_delay` | joint stage 사이 시간 간격 |
| `envelop_non_thumb_tau_sign` | 검지·중지·약지·새끼 torque 방향 |
| `envelop_thumb_tau_sign` | 엄지 torque 방향 |

예를 들어:

```text
alpha1 = 3.0
envelop_tau_scale = 0.025

torque = min(3.0 × 0.025, 3.0) = 0.075
```

토크가 너무 강하면 `envelop_tau_scale`을 낮추십시오.

---

## 5. Grip Force Command

일반 grasp와 특수 grasp mode의 force 또는 torque 크기를 조절합니다.

| Topic | Type |
| --- | --- |
| `/dg5f_grasp_control/alpha1_cmd` | `std_msgs/msg/Float64` |

예시:

```bash
ros2 topic pub --once /dg5f_grasp_control/alpha1_cmd std_msgs/msg/Float64 "{data: 4.0}"
```

동작 영향:

- `grasp_type=1~5`: 엄지(Finger ID 1) magnitude이며 거리 비례
  nominal distribution과 4F·5F 평형 보정의 기준값
- `grasp_type=6`: `alpha1 × envelop_tau_scale`로 active joint torque 결정

값이 클수록 grasp force가 커지고, 작을수록 작아집니다.

---

## 6. Rotation Matrix Command

로봇팔 끝에 hand가 장착된 경우 hand frame 기준 중력 방향과 world 기준 명령을
계산하기 위한 rotation matrix를 전달합니다. Hand controller는 특정 로봇팔의
API나 kinematics에 직접 의존하지 않으며, 외부 시스템에서 아래 topic 규약에 맞는
`R_hand_to_world`만 보내면 됩니다.

| 구분 | 값 |
| --- | --- |
| Left topic | `/dg5f_grasp_control/rotation_matrix_cmd` |
| Right topic | `/dg5f_grasp_control/right/rotation_matrix_cmd` |
| Type | `std_msgs/msg/Float64MultiArray` |
| Data | row-major `3 × 3` rotation matrix, 총 9개 값 |
| 의미 | hand (`link_base`) 좌표의 벡터를 world 좌표로 회전하는 행렬 |
| 발행 주체 | RB5 또는 hand가 장착된 외부 로봇팔 측 node |
| 구독 주체 | real hand controller, MuJoCo controller, Web UI |

보내는 값은 row-major 순서의 `3 × 3` rotation matrix입니다.

```text
R_hand_to_world =
[ r00 r01 r02
  r10 r11 r12
  r20 r21 r22 ]
```

따라서 hand frame의 벡터 `v_hand`와 world frame의 벡터 `v_world` 관계는
다음과 같습니다.

```text
v_world = R_hand_to_world × v_hand
v_hand  = R_hand_to_worldᵀ × v_world
```

Identity matrix 예시:

```bash
ros2 topic pub --once \
  /dg5f_grasp_control/rotation_matrix_cmd \
  std_msgs/msg/Float64MultiArray \
  "{data: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}"
```

오른손은 같은 메시지를 `/dg5f_grasp_control/right/rotation_matrix_cmd`로
발행합니다.

Real controller는 유효한 행렬 9개를 수신할 때마다 저장된 행렬과 hand frame의
중력 벡터를 즉시 갱신합니다.

```text
g_hand = R_hand_to_worldᵀ × [0, 0, -9.81]
```

이 `g_hand`는 이후 모든 control loop에서 MuJoCo hand model의 중력보상 torque를
계산하는 데 자동으로 사용됩니다. World frame으로 들어온 상대 위치 명령도 같은
행렬을 사용하여 `link_base` frame으로 변환합니다.

웹 UI도 같은 행렬을 구독하여 `link_base` 기준 debug 위치와 힘을 월드 좌표로
변환합니다.

```text
F_world = R_hand_to_world × F_link_base
```

행렬을 수신하기 전에는 controller와 UI 모두 identity matrix를 기본값으로
사용합니다. 이때 UI에는 `WORLD · DEFAULT I`로 표시되며, topic message를 수신하면
즉시 실제 행렬로 교체되어 `WORLD · TOPIC`으로 바뀝니다. 따라서 현재처럼 hand를
고정 설치하고 `link_base`와 world의 축이 같다면 identity를 별도로 발행하지 않아도
됩니다.

로봇팔에 장착하여 자세가 변하는 경우에는 로봇팔 측 node가 현재 자세로 계산한
행렬을 계속 발행해야 합니다. `Float64MultiArray`에는 timestamp가 없고 message가
자동 보관되지 않으므로, hand controller와 Web UI를 재시작한 뒤에도 새 행렬이
수신될 수 있도록 일회성이 아닌 주기 발행을 사용합니다. 발행이 중단되면 실행
중인 controller는 마지막으로 수신한 행렬을 계속 사용합니다.

rotation matrix topic을 보내지 않으면 model 내부 기본 중력 방향을 사용합니다.

MuJoCo에서도 같은 topic을 받아 simulation model의 중력 방향과 gravity compensation 계산에 반영합니다.

수신 확인:

```bash
export ROS_DOMAIN_ID=73
ros2 topic info /dg5f_grasp_control/rotation_matrix_cmd --verbose
ros2 topic echo /dg5f_grasp_control/rotation_matrix_cmd --once
# 오른손은 위 topic 경로에 /right를 추가
```

Real controller terminal에 아래 로그가 출력되면 행렬 수신과 중력 방향 갱신이
완료된 것입니다.

```text
Updated hand gravity vector: [..., ..., ...]
```

---

## RB5 Rotation Matrix Publisher Test Example

최상위의 `rb5_payload_gc_rotation_pub.py`는 위 topic interface를 RB5에서 시험하기
위한 예제 코드입니다. Hand controller의 필수 구성요소는 아니며, 실제 통합에서는
사용할 로봇팔 측 node가 동일한 topic, message type, 행렬 정의만 만족하면 됩니다.

이 테스트 코드는 RB5 joint state로 TCP 자세를 계산하고, hand 고정 장착 회전을
반영한 `R_link_mount_to_world`를 row-major 배열로 주기 발행합니다. 현재 hand
model에서 `link_mount`와 `link_base`는 위치 차이만 있고 축 방향은 같으므로 이
회전행렬을 `R_hand_to_world`로 사용할 수 있습니다.

RB5 테스트에서는 RB5 제어와 hand 제어를 별도 process로 실행합니다.

Terminal 1: 오른손 hand controller

```bash
cd ~/hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch dg5f_grasp_control grasp_with_effort_right.launch.py
```

Terminal 2: RB5 rotation matrix publisher

```bash
cd ~/hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
python3 rb5_payload_gc_rotation_pub.py
```

테스트 코드가 발행하는 topic:

```text
/dg5f_grasp_control/right/rotation_matrix_cmd
```

이 예제 publisher는 오른손 topic을 발행합니다. 왼손과 연결할 때는
`ROTATION_MATRIX_TOPIC`을 `/dg5f_grasp_control/rotation_matrix_cmd`로
바꿔 실행합니다.

`rb5_payload_gc_rotation_pub.py` 대신 다른 로봇팔을 사용해도 hand 측 코드는 변경할
필요가 없습니다. 해당 로봇팔에서 현재 `R_hand_to_world`를 계산하여 같은 topic으로
발행하면 좌표계 변환과 hand 중력보상이 자동으로 갱신됩니다.

---

## Main Parameters

주요 parameter는 다음 파일에서 조절합니다.

```text
src/real/dg5f_grasp_control/config/grasp_real_common.yaml
src/real/dg5f_grasp_control/config/grasp_real_left_gains.yaml
src/real/dg5f_grasp_control/config/grasp_real_right_gains.yaml
```

공통 파일에는 토픽, 제한, timeout 등 양손 공통값이 있고, pose/grasp,
Translation, Rotation, collision, envelop 게인은 좌우 gain 파일에서 각각 조절합니다.
FK/Jacobian과 pose 및 측정 마찰 파라미터도 런타임 `hand_side`에 따라 좌우 구현을
선택합니다. 오른손 중력보상은 `dg5fs_right_w_mount.urdf`를 사용합니다.

| Parameter group | Main parameters |
| --- | --- |
| ROS topics | `joint_state_topic`, `effort_topic`, `command_topic`, `pose_topic`, `relative_rotation_deg_topic`, `debug_topic` |
| Debug visualization | `debug_frame_id`, `debug_publish_hz` |
| Pose PD | `pose_kp`, `pose_kd`, `pose_pd_limit` |
| Friction | `fric_scale`, `fric_tanh_k`, `fric_limit` |
| Groped grasp (type 1~5) | `alpha1`, `groped_tau_limit`, `rotation_force_balance_max_alpha_ratio`, `force_balance_error_ramp_sec` |
| Collision repel | `min_tip_distance`, `collision_repel_gain`, `collision_repel_limit` |
| Type 6 | `envelop_tau_scale`, `envelop_joint_delay`, torque signs |
| Translation (type 1~5) | `relative_translation_kp`, `relative_translation_kd`, force limits, velocity filter |
| Relative rotation (type 1~5) | `relative_rotation_position_*`, `relative_rotation_force_limit`, `relative_rotation_radius_min`, `relative_rotation_reference_ramp_sec` |

MuJoCo도 같은 YAML 파일을 읽으므로 parameter를 한 곳에서 관리할 수 있습니다.

`Pre-rotation 2` (pose type 6) shares pose PD gains/limits with `Pre-rotation`
(type 5), including the pinky J1 override. Its middle targets are
[0.0578, 0.0042, 1.5924, 0.1569] rad and pinky targets are
[0.5424, 1.3137, 0.8250, 1.0837] rad; other fingers retain type-5 targets.
Both initial poses now share the original Continuous rotation release/move
sequence and pre-rotation PD gains. The separate blind-regrasp UI entry is removed;
the direction-toggle button is retained for the shared sequence.

Continuous rotation uses the same middle → ring/index → thumb → pinky group
schedule for both pose types, with shared release angles, move targets, timings
and pose PD gains. Starting from an active 5F grasp preserves grasp-force control and uses the
original settled-5F manipulation path for both pose types. Starting directly
from either pre-grasp pose uses the existing pose-control sequence. Initial/reset targets come from the selected pose (5 or 6).
There is one UI entry; the start behavior depends on grasp/pre-grasp state,
not which of the two initial poses was selected.

The shared Continuous rotation direction button queues one reversal at the
next completed group boundary (including the pinky release-only boundary).
The current group finishes before order reverses, for both pose types.
