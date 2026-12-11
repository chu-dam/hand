# DG5F-S Web Control UI

React + TypeScript 기반의 DG5F-S 고수준 제어·시각화 화면입니다. 브라우저가
`roslib`으로 rosbridge WebSocket에 연결하여 실제 ROS 2 topic을 구독하고
발행합니다.

```text
DG5F-S controller ── ROS 2 topics ── rosbridge :9090 ── browser UI :8080
```

현재 버전은 다음 기능을 제공합니다.

- 선택한 손의 `/dg5f_s_left|right/joint_states` 기반 20관절 상태 표시
- controller와 동일한 좌우 URDF/CAD mesh 기반 실시간 3D hand
- 선택한 손의 `GraspDebug` 기반 3D fingertip, centroid, 계산 force overlay
- 손가락별 `total_forces`와 축별 합력의 X/Y/Z 실시간 이력 그래프 및 시간 초기화
- 마우스 회전·확대/축소·이동 및 force vector 크기 조절
- 파지 후 활성화되는 Translation UI (`±X/±Y/±Z`, 상대 이동량 mm)
- Teaching, Pose, Grasp Type, 상대 회전 목표, Alpha1, hand rotation matrix 명령
- 오른손 `Pre-rotation` (`pose_type=5`) / `Pre-rotation 2` (`pose_type=6`)
- 두 자세는 초기 목표만 다르고, pose PD 게인과 Continuous rotation 동작을 공유
- 두 자세 및 해당 5F 파지에서 사용 가능한 `Continuous rotation` Start/Stop 버튼
- 기존 별도 `Blind regrasp sequence` 버튼은 제거하고 방향 전환 버튼은 유지
- 연결이 끊기거나 telemetry가 1초 이상 오래되면 모든 제어 명령 자동 잠금
- 회전행렬의 직교성 및 `det(R)≈1` 검증

> 화면의 force는 센서 측정값이 아니라 controller가 계산한 Cartesian force입니다.
> `RELEASE`는 emergency stop이 아니라 `grasp_type=-1` normal-pose 명령입니다.

## PCA 단면 표시

`5F` 파지(`GROPED_GRASP`, 활성 손가락 1–5)에서는 기존 구·지름 표시 대신
FK 손끝 다섯 점의 최적합 UV 평면에 보라색 PCA 타원을 표시합니다.
4지 이상 파지의 `polygon_centroid_3d`와 동일하게 손끝 평균을 원점으로 하고,
중심화된 점들의 첫 두 주축을 평면 U·V로 사용합니다. 화면에서는 3×3 공분산의
고유벡터로 동일한 SVD 평면을 계산하며, 축의 부호는 서로 다를 수 있습니다.
평면 법선은 손끝 배치에 따라 변하며 local X 방향으로 고정되지 않습니다.
손의 world orientation을 바꾸면 타원도 손과 함께 회전합니다.

PCA는 초기값만 제공합니다. UV 평면에 투영한 손끝 중심 5개 각각에 대해
`타원 표면까지의 부호 있는 최단거리 - 5 mm`의 제곱합을 최소화합니다.
손끝은 지름 10 mm인 원으로 가정하며, 타원 중심·두 반축·평면 내 각도를
동시에 보정합니다. 반축에서 5 mm를 단순 차감하는 방식은 초기값으로만 사용하며
최종 타원에 별도 차감을 하지 않습니다. 비선형 fitting에는 감쇠 최소제곱을 사용합니다.

패널에는 fitted 중심 XYZ, span `2a / 2b`, hand 좌표계의 장축 방향,
접촉 fitting RMS를 표시합니다. RMS가 1 mm를 넘거나 손끝 중심이 타원 내부에
들어가면 결과를 숨깁니다. 퇴화해 지나치게 커지는 해를 막기 위해 중심 이동은
PCA 초기 장반축의 2배, 반축은 0.1 mm부터 초기 장반축의 3배로 제한합니다.
반축 제곱의 차이가 합의 5% 이하이면 방향을 숨깁니다. 5F가 아닌 경우,
Teaching 중이거나 입력이 유효하지 않은 경우, 손끝 점들이 일직선인 경우에는
타원을 숨깁니다. 활성 손가락은 제어기 설정이며 실제 접촉 여부를 보증하지 않습니다.

평면은 최초 PCA 결과를 유지하고 중심과 장축은 그 평면 안에서 이동·회전합니다.
평면 밖의 손끝 오프셋은 fitting에서 제외하므로 실제 3D 구 접촉을 보장하지는
않습니다. FK가 손끝 중심이라는 가정, 물체의 타원 근사 및 sparse contact에 의존하며,
작은 RMS도 물체 전체 형상이나 치수의 정확성을 보증하지 않습니다.

PCA는 화면에서 기존 `GraspDebug.fingertip_positions`로 계산합니다. 기존 blind
회전의 release·높이 보정에 연결된 내부 구 추정과 UI→제어기 피드백은 유지합니다.
구 시각화 전용 미사용 helper와 해당 테스트는 제거했습니다(Git에서 복구 가능).

검증: `npm run build`, `node --experimental-strip-types src/ros/pcaGeometry.test.mjs`.

## 2F·3F·4F·5F 회전

Rotation 패널에서 상대 각도(0 제외, ±45°)를 입력하고 Rotate를 누릅니다.
2F-I·2F-M·3F·4F·5F의 활성 파지에서 사용할 수 있으며, 회전 중 중복 전송은 막습니다.
기존 TEST 버튼은 제거했습니다. 양의 방향은 hand +X를 향하는 UV 법선을
기준으로 한 오른손 법칙이며, 중심과 축은 명령 시작 시 고정합니다.

5F에서는 기존 타원 fitting 중심과 UV 평면을 유지합니다. 3F·4F에서는 기존 파지
중심과 손끝 최적합 평면을, 2F에서는 두 손끝 중점과 설정된 손바닥 법선을 사용합니다.
두 점만으로 평면을 고유하게 정할 수 없어 2F의 법선은 설정에 의존합니다.
제어기는 명령 당시 UV 평면에서
엄지→중지 FK 벡터를 시작 UV 평면에 투영해 시작 벡터와의 부호 있는 각도를 측정합니다.
각도 계산 함수는 사용 손가락 목록에 중지가 없으면 엄지→검지를 사용합니다.
실제 2F-I에서는 엄지→검지, 2F-M·3F·4F·5F에서는 엄지→중지를 사용합니다.
현재 타원의 장축·중심 fitting은 각도 추정에 사용하지 않습니다. 두 손끝 사이 거리나
그 변화량은 제한하지 않고, 투영 벡터가 수치적으로 0인 경우만 제외합니다.
활성 손가락에만 `(Kp × 각도 오차 − Kd × 엄지 기준 벡터 각속도) / 반경`에 따른 접선력을
더하고, 기존 접선 방향·파지력·토크 제한을 유지합니다. 잘못된 투영 벡터,
오래된 피드백은 회전 불가/중지 조건입니다. 손끝 기준 목표각 오차가 ±1° 이내면
즉시 `REACHED`로 종료하고 추가 회전력(P·D)을 제거합니다. 속도 감소에 의한
종료는 제거했으며, 램프 완료나 유지시간을 기다리지 않습니다. 1° 이하의 작은
명령은 처음부터 허용 범위 안이므로 움직이지 않고 종료될 수 있습니다.
새 명령 전까지 다시 힘을 주지 않습니다. 기존 timeout/error 처리는 유지하며,
기본 파지력도 유지합니다. 회전 timeout 기본값은 1초이고 오른손 설정은 3초입니다.
이전의 5점 공통 회전 RMS 잔차 검사는 제거했습니다. 이 값은 실제 물체 회전각
센서값이 아닌 엄지 기준 손가락 배치의 회전 추정값입니다. 타원 시각화 자체는 5F 전용으로 유지합니다.
Rotation 패널의 표시는 `손끝 추정각 / 손끝 기준 남은 각도`입니다.
회전력을 제거해도 명령 시작 시점부터 1.5초 동안은 유효한 각도 관측을 계속합니다
(`ellipse_rotation_observation_sec`). 관측 중에는 종료 상태와 회전력 0을 유지하며,
1.5초 이후에는 마지막 유효값을 표시합니다. 단, 기존 힘 timeout 설정이 더 길어
회전력이 아직 적용 중이면 제어에 필요한 피드백은 계속 유지합니다. 관측창 때문에
힘 적용 시간을 연장하거나 새 제동력을 추가하지 않습니다.
변경 후 Python 제어기를 재시작해야 새 회전 경로가 적용됩니다.

## 1. 준비

Node.js 24 LTS와 rosbridge가 필요합니다.

```bash
node --version
sudo apt update
sudo apt install ros-humble-rosbridge-suite
```

Node가 없다면 [Node.js 24 LTS 공식 배포본](https://nodejs.org/download/release/latest-v24.x/)을
먼저 설치합니다. 이 프로젝트에는 `.nvmrc`도 포함되어 있어 nvm 사용 시
`nvm install && nvm use`로 버전을 맞출 수 있습니다.

프런트엔드 의존성 설치:

```bash
cd ~/hand/web_ui
npm ci
```

## 2. 실행

### rosbridge와 웹 UI 한 번에 실행

손 컨트롤러를 별도 터미널에서 먼저 실행한 뒤 다음 명령을 사용합니다.

```bash
cd ~/hand
export ROS_DOMAIN_ID=73
./start_web.sh
```

`9090 포트가 이미 사용 중`이라고 나오면 이전 rosbridge 프로세스를 확인합니다.

```bash
ss -ltnp 'sport = :9090'
pgrep -af 'rosbridge|ros2 launch rosbridge'
```

`ros2 launch rosbridge_server ...`의 PGID가 `34769`로 확인된 사례라면 다음처럼
종료한 뒤 다시 실행합니다.

```bash
kill -INT -- -34769
sleep 1

cd ~/hand
./start_web.sh
```

PID/PGID는 실행할 때마다 달라지므로 `34769`는 실제 조회된 PGID로 바꿔야 합니다.
기존 `start_web.sh` 터미널이 남아 있다면 그 터미널에서 `Ctrl+C`를 누르는 것이
가장 안전합니다.

스크립트는 기본적으로 `ROS_DOMAIN_ID=73`과 로컬 주소
`127.0.0.1:9090/8080`을 사용합니다. 별도로 실행한 손 컨트롤러도 반드시 같은
domain을 사용해야 합니다. 다른 domain이 필요하면 다음처럼 실행합니다.

```bash
ROS_DOMAIN_ID=42 ./start_web.sh
```

실행한 구성 요소의 로그는 한 터미널에 함께 표시됩니다. 종료 전 웹에서
`RELEASE`를 누르고 `NORMAL_POSE`를 확인한 다음 `Ctrl+C`를 누르십시오.
`start_web.sh`는 자신이 실행한 rosbridge와 웹 UI만 종료하여 기존 손 컨트롤러는
유지합니다.

아래 내용은 각 구성 요소를 별도 터미널에서 직접 실행하는 방법입니다.

실제 hand controller가 이미 실행 중인 상태에서 별도 terminal을 엽니다.

Terminal A — rosbridge:

```bash
source /opt/ros/humble/setup.bash
source ~/hand/install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch rosbridge_server rosbridge_websocket_launch.xml
```

workspace를 source한 terminal에서 rosbridge를 실행해야 custom
`dg5f_grasp_interfaces/msg/GraspDebug` type을 찾을 수 있습니다.

Terminal B — 같은 PC에서만 UI 사용:

```bash
cd ~/hand/web_ui
npm run dev
```

브라우저에서 `http://127.0.0.1:8080`을 엽니다. 기본 WebSocket 주소는
`ws://127.0.0.1:9090`입니다.

다른 PC에서 접속해야 할 때만 다음처럼 LAN 공개 모드를 사용합니다.

```bash
cd ~/hand/web_ui
npm run dev:lan
```

제어 PC에서 `http://ROBOT_PC_IP:8080`을 열면 UI가 같은 hostname의
`ws://ROBOT_PC_IP:9090`에 자동 연결합니다. WebSocket 주소가 다르면 화면 상단
입력창에서 변경하거나 다음 query parameter를 사용할 수 있습니다.

```text
http://ROBOT_PC_IP:8080/?rosbridge=ws%3A%2F%2FROSBRIDGE_IP%3A9090
```

rosbridge는 ROS topic publish 권한을 브라우저에 노출합니다. `dev:lan`과 9090
포트는 격리된 연구실 LAN에서만 열고, 공용 Wi-Fi나 인터넷에는 공개하지 마십시오.

## 3. 정상 상태 확인

화면 상단이 다음 상태가 되면 명령 버튼이 활성화됩니다.

```text
ROS CONNECTED · HAND LIVE · DEBUG < 1.0s · Commands READY
```

`ROS CONNECTED`인데 `HAND` 또는 `DEBUG`가 `WAITING`이면 다음을 확인합니다.

```bash
source /opt/ros/humble/setup.bash
source ~/hand/install/setup.bash
export ROS_DOMAIN_ID=73
ros2 topic hz /dg5f_s_left/joint_states
ros2 topic hz /dg5f_grasp_control/debug
```

오른손 선택 시에는 각각 `/dg5f_s_right/joint_states`와
`/dg5f_grasp_control/right/debug`를 확인합니다.

`GraspDebug`만 보이지 않으면 rosbridge를 종료한 뒤 반드시 workspace를 source하고
다시 실행합니다.

## 4. 제어 안전 조건

- `JointState`와 `GraspDebug`가 모두 최근 1초 안에 수신될 때만 명령 가능
- Translation은 일반 `grasp_type=1~5`에서만 활성화되며,
  `Vector3Stamped(world)` 상대 목표를 ROS로 보내 3축 Cartesian impedance로 이동함
- 실제 하드웨어 이동 명령이므로 최초 시험은 `1 mm`로 하고 RELEASE를 준비할 것
- Teaching Mode 중 Pose, Grasp, Alpha1, Release 명령 잠금
- Relative Rotation은 `controller_state=GROPED_GRASP`인 `grasp_type=1~5`에서만
  활성화되며 Teaching Hold 또는 `force_balance_error` 중에는 거부하고 0이 아닌
  signed degree만 허용
- hand orientation matrix는 `NORMAL_POSE`에서만 적용 가능
- matrix 입력은 빈칸·비유한값·비직교행렬·반사행렬을 거부
- 명령 전송 메시지는 적용 완료를 의미하지 않으므로 화면의 Debug echo를 확인

Translation의 `Move`는 선택한 World 축과 0~20 mm 이동량을 다음
topic에 SI 단위(m)로 발행합니다.

```text
/dg5f_grasp_control/relative_translation_cmd (geometry_msgs/msg/Vector3Stamped)
```

오른손은 `/dg5f_grasp_control/right/relative_translation_cmd`를 사용합니다.

제어기는 최신 hand-to-world 회전행렬로 명령을 `link_base`로 변환하고, 명령 순간의
각 fingertip 현재 위치에 상대 변위를 더해 목표를 저장합니다. 각 손가락의 3-D
위치 오차 PD 힘을 활성 손가락 수로 나눠 기존 파지력에 더하고 `Ji.T`로 관절
토크를 계산합니다.
기본 timeout은 3초이고, timeout/error 시 이동 추가 힘을 제거합니다.

Rotation 입력은 현재 물체 자세 기준의 상대 각도입니다. 양수는 CCW, 음수는 CW이며
다음 topic으로 degree 단위 그대로 발행합니다.

```text
/dg5f_grasp_control/relative_rotation_deg_cmd (std_msgs/msg/Float64)
```

오른손은 `/dg5f_grasp_control/right/relative_rotation_deg_cmd`를 사용합니다.
연속 회전 버튼은 오른손 Pre-rotation 상태에서
`/dg5f_grasp_control/right/continuous_rotation_cmd` (`std_msgs/msg/Bool`)로
pose-PD 반복 시퀀스의 Start/Stop을 전송합니다.

일반 `grasp_type=1~5`는 항상 `Cv=Cg`를 사용합니다. 엄지(Finger ID 1)의
`alpha1`을 기준으로 centroid 거리 비례 nominal force를 만들며, 4F·5F는 비음수
3차원 평형 해로 보정합니다. 최소 한 번의 정상 control cycle 후 유효한 상대 회전
명령은 별도 centroid 전환 없이 즉시 `controller_phase=rotating`이 됩니다. 회전
시작 때 저장한 엄지 위치 `Pt,0`를 pivot으로 사용합니다. 엄지에는 회전 추가력을
주지 않고, 현재 엄지 병진을 따라가는 비엄지 손가락 목표
`Pi,d=Pt+R(Pi,0-Pt,0)`를 만들고,
`Fr,i=[kr(Pi,d-Pi)+kd(Pdot_i,d-Pdot_i)]/rho_i`를 기존 파지력에 더해
`Ji.T`로 변환합니다. 도달 뒤에도 목표 PD를 유지하지만, 명령 시작 후 2초가
되면 회전 추가력을 제거합니다.
현재 손끝 좌표로 목표를 다시 생성하지 않습니다.
UI에는 target, fingertip 접촉 형상으로 추정한 current angle, remaining angle,
command moment가 표시됩니다. 평형 계산이 안전 제한을 넘으면
`force_balance_error`가 표시되고 grasp type을 다시 선택할 때까지 회전 명령을
거부합니다. 물체 pose 센서값이 아니므로 접촉 미끄러짐이 있으면 실제 물체각과
표시값이 달라질 수 있습니다.

## 5. 빌드

```bash
cd ~/hand/web_ui
npm run build
npm run preview
```

production 결과는 `web_ui/dist/`에 생성됩니다.

## 6. 실시간 3D 모델

3D 화면은 선택한 손에 맞는 mount 없는 `dg5fs_left.urdf` 또는
`dg5fs_right.urdf`와 visual mesh를 사용합니다. 해당 JointState의 `name[i]`와
`position[i]`를 이름
기준으로 대응시켜 20개 관절에 radian 값을 그대로 적용하므로, 배열 순서가 바뀌어도
동일하게 동작합니다. 별도의 `/tf` 구독은 필요하지 않습니다.

`GraspDebug`의 fingertip, total force, `Cg`, `Cv` 원본은 모두 `link_base`
기준입니다. UI는 왼손 `/dg5f_grasp_control/rotation_matrix_cmd` 또는 오른손
`/dg5f_grasp_control/right/rotation_matrix_cmd`에서 row-major
`R_hand_to_world`를 구독하여 위치와 힘을 월드 좌표로 회전하고, 3D 화면의
고정된 X/Y/Z 월드 축과 힘 이력 그래프에 표시합니다.

```text
p_world = R_hand_to_world × p_link_base
F_world = R_hand_to_world × F_link_base
```

컨트롤러의 model 기본 중력 `[0, 0, -9.81]`과 동일하게, 행렬을 아직 수신하지
않았으면 UI는 identity matrix를 기본값으로 사용하고 `WORLD · DEFAULT I`로
표시합니다. 선택한 손의 rotation matrix topic이 들어오면 즉시 해당 행렬로
교체되고 상태가 `WORLD · TOPIC`으로 바뀝니다. 따라서 고정 설치로 두 좌표계가
같으면 별도 입력 없이 바로 사용할 수 있습니다. RB5 사용 시에는
`rb5_payload_gc_rotation_pub.py`를 계속 실행합니다. 이 topic에는 timestamp가
없으므로 UI는 각 `GraspDebug` 수신 시점의 최신 행렬을 사용합니다.

Force scale의 단위는 `mm/N`이고 화면의 화살표 길이만 바뀌며 controller 계산에는
영향을 주지 않습니다.

- 왼쪽 drag: 회전
- wheel 또는 pinch: 확대/축소
- 오른쪽 drag: 이동
- `Reset view`: 초기 카메라 복원

브라우저용 URDF와 mesh는 `public/robot/dg5f_s_description/`에 포함되어 production
build에서도 ROS package 경로와 무관하게 로드됩니다.

#### PCA-plane surface preview (UI experiment)

The surface now follows the same **current PCA ellipse plane** drawn in the hand
scene. Its normal is the height direction, oriented toward hand +X. The plane,
origin and ellipse aspect ratio update with each valid 5F grasp; no initial UVN
frame is held fixed. The removed comparison table and reference-save controls
are replaced with an isolated 3D surface preview. The preview has orbit/zoom
controls and an orange arrow indicating the PCA plane normal.

`Height exaggeration` (fixed at 10×) stretches only the normal direction in this isolated
preview, about the middle of the observed height interval. It does not change
the fitted coefficients, the surface in the main hand view, or any feedback.
Cross-section dimensions retain the current PCA ellipse aspect ratio. The
existing four-parameter fit is performed after area-preserving ellipse
normalization. The main surface and preview hide when the current 5F data cannot
support a fit, including less than 2 mm normal-height variation.

This remains a local fixed-aspect-ratio elliptical-section approximation over
observed heights, not a full object reconstruction.

The isolated preview has a `Taper exaggeration` slider (1–20×, initially 5×).
It scales radius deviations about the fitted radius at the midpoint of the
observed interval, preserving PCA aspect ratio. Exaggeration is limited to
keep the smaller radius at least 5% of the midpoint radius. Thick contours mark
the smaller end blue and the larger end red. Height exaggeration is fixed at
10×. The header shows live PCA-normal slope, actual equivalent diameter
difference and an applied-scale limit if needed; explanatory legends remain.

The UI/control behavior has been restored to the version at the fixed-height
request: the in/out badge uses **final local-X radius slope** with threshold
0.0, and displays the cached signed IK target in mm. Positive slope is `in`
and requests `15*slope` mm; negative is `out` and requests `17*slope` mm, capped
at ±4 mm. Initial idle 5F collects one stable final estimate; subsequent final
updates use the original post-rotation pinky-regrasp gate: 5 samples at 50 ms,
each within ±0.006 of their mean. Direct blind initial settle retains its
original capture behavior. Intermediate captures do not overwrite the final.

The PCA area-difference model, percentage target/gain, and separate pre-middle
wait stage are removed. The preview is a live visualization and does not drive
feedback. The two additional area-experiment ROS message fields were removed;
restart controller and rosbridge together after rebuilding interfaces/controller,
and refresh the UI so both use the restored message schema.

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

#### Pre-rotation 2: direct local surface fit

Pose 6 directly fits five saved virtual contact points to a local
surface with height fixed along hand local X:

`(y-cy)^2 + (z-cz)^2 = r0^2 + k*(x-x0)`

The existing scaled-QR fitter jointly estimates the transverse centerline,
reference radius and squared-radius slope. The preview uses only the observed
minimum/maximum X interval and actual dimensions (1×). It displays the five
colored virtual contact points, fitted translucent surface and contour lines,
plus the PCA ellipse as a dark-red dashed reference. The PCA reference is not
a surface constraint or an extra observed section. An orange arrow marks +X.
The preview and hand viewer use the actual hand-to-world orientation.

The main readout shows in/out with signed correction in mm and radius slope
in mm/mm above the surface. It retains the contact points even
when there is insufficient data to fit a surface. The minimum observed X span is
2 mm. A rendered model is still a heuristic, not proof of circular sections.
This is a local first-order taper model: a sphere near its widest section is
expected to look approximately cylindrical over the observed interval, not to
reconstruct both sides of the full sphere.

The previous per-finger section construction, inverse display, normalization,
forced section ordering and shape/height exaggeration are no longer used by
pose 6's active view. Historical section geometry helpers/tests remain for
comparison but do not drive this view. Pose 5 retains its prior PCA-plane
preview. The pre-middle estimation gate described below controls when pose 6 updates
this view and its feedback target.

Virtual contacts retain the same construction: an initial FK-based PCA/contact
fit supplies the seed center; FK already includes the physical 5 mm thumb extension; every tip is
moved 9 mm toward the seed center. Pose 6's separate reference PCA ellipse is
refitted on those contact points with zero additional tip radius. Those points
are supplied directly to the new local-X surface fitter. No estimated 3D
object-center position or CAD model is assumed.

#### Pre-rotation 2 slope feedback gain

Pose 6 uses a zero slope target with separate regrasp-X gains:
error = radius slope; positive error ×10 mm and negative error ×20 mm.
Thus slope 0.1 requests +1 mm and slope -0.1 requests -2 mm; requests remain capped at ±4 mm. Pose 5 retains its
existing target and +15/-17 mm coefficients. Accepted stable slope updates select the gain by pose type. Regrasp IK application
sites, direction conventions, stability timing and unreachable-target handling
are unchanged. The common YAML exposes `surface_feedback_pose2_positive_mm`
and `surface_feedback_pose2_negative_mm`.

#### Pre-rotation 2: final pre-middle snapshot

Pose 6 first estimates and commits the surface when the initial idle 5F grasp
stabilizes, before the user starts rotation. It then holds that result. During
continuous manipulation started from an active 5F grasp, subsequent estimates
occur in `blind_surface_estimate`, immediately before middle-finger release.
The hand holds all five fingers while waiting. Intermediate regrasp stages do
not update pose-6 surface feedback. The pre-grasp-only pose-control path and
pose-5 behavior remain unchanged.

Samples use the existing 50 ms interval; five consecutive slopes must each
lie within ±0.006 of their mean. The five contact snapshots are then averaged
and refitted once. This final fit supplies both the feedback slope and the
saved contact geometry shown in the viewer. Invalid or unstable windows keep
waiting; they do not overwrite the previous final. Forward and reverse order
both enter this gate before releasing middle.

The UI retains the last committed surface until the next commit and shows
`in` for slope ≥0, `out` for slope <0, and the signed requested
X offset in mm (capped at ±4 mm). This is the IK target correction;
actual achievable displacement can be smaller under existing IK limits.

`GraspDebug` now includes `surface_feedback_snapshot_id` and
`surface_feedback_contact_points`. Rebuild the interfaces and controller,
restart both the controller and rosbridge with the rebuilt workspace sourced,
and refresh the UI to use the updated wire format.


#### Pre-rotation 2: single local-X surface preview

The experimental second preview and circle/ellipse comparison table have been
removed. Pose 6 shows only `Local X · Circle`, using the final stable contact
snapshot, actual dimensions and hand-to-world orientation. Its dark-red PCA
reference ellipse remains; there is no separate PCA-normal/elliptical surface
window. In/out and the requested IK correction still use the circular local-X
controller estimate. This UI cleanup does not change rotation control gains.

#### Physical thumb FK and pose-6 centroid rotation

The shared left/right FK models include the measured thumb terminal length
of 36.8 mm (formerly 31.8 mm). The right analytic Jacobian is differentiated
at this extended endpoint; the left numerical Jacobian uses the same updated
FK. This geometric correction affects all poses and FK-based grasp/IK/debug
calculations, not only pose 6. Backend and UI virtual-contact construction
no longer add another 5 mm. Their optional 9 mm radial surface approximation
is retained for the surface visualization/height-feedback path.

For pose 6's manual Rotation command, the command-time regular-grasp geometric
centroid `cg` is the fixed pivot. For 4/5 fingers this is the signed-area
polygon centroid on the best-fit FK plane, mapped back to hand 3D coordinates;
it is not the arithmetic point mean or an ellipse center. The FK PCA plane
supplies the axis, oriented toward hand +X. The controller needs no ellipse
fit or tip-radius assumption for that pose-6 rotation frame. Moment arms use
distance perpendicular to the axis, ||n × (p-cg)||. Rotation angle observation,
force allocation and torque mapping use the FK endpoints with the thumb length
already included. Existing grasp force, bounded wrench allocation, damping,
observation and stop/error handling remain active. The centroid is a grasp
reference, not an independently measured object center of mass.

These changes do not replace continuous rotation's joint-PD sequence with
force rotation yet. Restart the controller after rebuilding and refresh the UI;
no additional ROS message changes are required for this correction.


Pose-6 Rotate availability no longer depends on the old 5F ellipse-fit gate;
the controller validates its FK plane and grasp centroid. The Moment card
retains an absolute `Peak seen` value from received debug samples after the
command stops, resetting for each newly observed rotation/hand/idle state.
It is a sampled commanded-moment diagnostic, not measured physical torque;
a short peak between debug messages may be missed. No rotation gain change
is included in this diagnostic/UI correction.


#### Pose-6 small-angle startup assistance

At the existing gains a stationary 5F 5-degree command requests roughly
0.1745 N.m after its reference ramp, versus 0.5236 N.m for 15 degrees (before
force/torque limiting). Pose 6 now adds startup assistance for commands from
5 degrees up to, but excluding, 15 degrees. At zero observed travel, the P
request is bounded by the existing 15-degree P effort and follows the same
smooth ramp. For 5F, forward FK motion detection now initiates a 30 ms smooth
fade of the added part. The existing 1-degree travel cap remains a fallback.
Both the speed-fade latch and maximum forward travel prevent re-arming after
recoil or a stall. D damping, position hold, force/torque limits,
1-degree stop tolerance and timeout remain unchanged. It is not an integral
term or a continuously increased P gain; physical breakaway is unverified.

The common YAML exposes `pose2_rotation_startup_min_deg`,
`pose2_rotation_startup_reference_deg` (0 disables assistance), and
`pose2_rotation_startup_fade_deg` (fallback travel cap). Commands below 5 degrees, commands at least
15 degrees, and other poses retain their previous control effort. `Peak seen`
can show the observed commanded-moment increase; it is not measured torque.


#### Pose-6 5F rotation: point-cloud angle and FK-velocity damping

For manual Rotation in pose 6 with all five fingers active, angle feedback now
uses equal-weight planar rigid registration of all five command-time/current
FK endpoints in the fixed initial PCA plane. Each point set's arithmetic mean
is subtracted to separate translation from rotation. Angle is obtained by
atan2(sum cross2D, sum dot2D), directly against the initial snapshot; it is not
an angular-velocity integral. The grasp centroid remains the fixed control
pivot and is not replaced by the registration mean. The former thumb-middle
(or thumb-index) angle is retained only as a diagnostic for this 5F mode.
Other poses and 2..4F retain their existing pair-angle path.

The pose-6 angle/residual update interval is now 10 ms, but the 5-point fit runs
synchronously without the old worker queue. The D rate is computed each
control cycle from all five J(q)*qdot fingertip velocities, after subtracting
translation and projecting into the fixed plane. Its low-pass filter uses
actual elapsed time and a default 20 ms time constant. Angle updates do not
come from this filtered rate. Thumb FK/J already include the physical 5 mm.

Fit RMS is the centered 3-D mismatch after the constrained planar rotation,
so it also detects out-of-plane changes. Initial test thresholds are:
<=2 mm: full P drive; 2..5 mm: linear reduction; >=5 mm:
latch controlled braking with P drive off. Independent centroid hold continues.
Damping is kept independently of fit confidence, while ordinary grasp continues.
A reduced-confidence fit cannot declare the angle target reached. Invalid
geometry/velocity/configuration still ends manipulation with rotation_error;
the existing timeout, goal latch and post-stop observation window remain.
Small residual is repeatability of this model, not proof of true object angle.

The Rotation panel displays `5F FK estimate`, the old `Pair angle`, `Fit RMS`,
`Drive scale`, and the filtered `FK angular speed`. New debug fields require
rebuilding interfaces/controller, restarting BOTH controller and rosbridge
with the rebuilt workspace sourced, and refreshing the UI. Do not reuse a
rosbridge process with the old message schema. No hand processes are restarted
automatically by the implementation.


#### Controlled stop for pose-6 5F Rotation

Startup assistance reference is restored to 15 degrees (stationary
5F 5-degree P request about 0.5236 N.m before limiting), retaining the controlled
braking changes. This raises only the early-motion assistance; normal P/D
gains and force/torque limits are unchanged. Point registration
runs every 10 ms. Goal proximity, directional target crossing, fast approach
within a 30 ms observation/filter horizon, large fit residual, and the normal
rotation timeout enter a latched `rotation_braking` phase. P drive never
restarts during braking even if the fit recovers or the hand recoils.

FK damping is independent of P-drive confidence. Its allocated force field
is checked against the current FK velocities; positive-power damping from a
stale rate or deformed geometry is rejected. Independent centroid hold remains
active. Braking finishes after filtered AND raw rates are at most 2 deg/s for
50 ms and the minimum 150 ms braking window has elapsed. It is bounded
by a 0.5 s brake window, with D effort faded over the last 20% of that window.
Data/geometry errors still remove manipulation immediately.

The UI disables Rotate during BRAKING. Completion can report REACHED,
STOPPED after crossing, a large-fit-residual stop, or a brake timeout with
possible residual motion. A target crossing is not proof of exact final
angle. Peak seen includes braking moments, not only forward startup effort.
The original ordinary grasp remains active throughout. No ROS schema change
is needed for this stop update; restart the controller and refresh the UI.


#### Startup assistance ends on detected FK motion

Pose-6 5F manual rotation now detects forward motion when BOTH raw and filtered
FK angular speeds exceed 2 deg/s in the commanded direction continuously for
10 ms. Detection is evaluated even if the ramped position error temporarily
changes sign. Once detected, a smoothstep fade removes the additional startup
assistance over 30 ms, without waiting for one degree of travel. Detection is
latched: slowing, stopping or reversing does not re-enable assistance within
the command. A fresh command/cancel resets detection.

The original 1-degree travel fade is retained as an upper bound; this update
can only reduce the old assistance, never increase it. Stationary startup
capacity, ordinary P/D, residual gating and controlled braking are unchanged.
2..4F keep their previous travel-based assistance path. The calibration
parameters are `pose2_rotation_startup_speed_deg_s`,
`pose2_rotation_startup_detect_sec`, and `pose2_rotation_startup_fade_sec`.
Invalid active settings fail closed. Restart the controller after rebuilding;
no ROS schema or UI changes are needed. Physical motion-onset detection still
uses FK motion as a proxy, not measured object motion.


### Persistent YZ position PD (pose-6 manual 5F)

Initial corrected-FK polygon centroid is captured after 200 ms of low joint
speed, or when a valid manual Rotate starts earlier. It remains the hand-local
reference across Rotate commands. This is grasp geometry, not measured object COM.
The reference survives partial regrasp; correction pauses until 5F resumes.
New pose/release/Teaching/intentional translation clears the reference.
Continuous joint-PD rotation retains its existing behavior and pauses this loop.

Only current YZ position error and its filtered velocity are used. There is no
integrated target, no 2 mm/s velocity ramp and no anti-windup state:

```
e = current_FK_centroid - reference_centroid
r_YZ = limit_norm(-e_YZ, 0.008 m)
v_YZ = -filtered_centroid_velocity_YZ
J_YZ = fingertip_Jacobian[1:3, :]
J_dagger = J_YZ.T @ inverse(J_YZ @ J_YZ.T + 0.003**2 * I)
delta_q = J_dagger @ r_YZ
delta_qdot = J_dagger @ v_YZ
tau_YZ = 1.2 * delta_q + 0.05 * delta_qdot
```

The same error/velocity/Jacobian gives the same output on every cycle. When
error and velocity are both zero, correction is zero immediately. The
instantaneous correction is mapped through the existing equivalent-force/J.T
pipeline and torque budgets; it does not introduce an actuator position controller.
X is free, so allocated YZ correction forces are `[0,Fy,Fz]`. X height feedback
remains in regrasp. No initial joint posture is locked against rotation.

Current bounds: 8 mm instantaneous position correction
(`pose2_yz_offset_limit_m`, legacy name; not a cumulative state), 10 degrees
joint correction, 10 degrees/s mapped derivative error, 8.4 N net force and
0.14 Nm added per joint. Ordinary grasp receives priority, then YZ correction,
then rotation. Final compensation/actuator clipping remains active. More than
25 mm YZ reference drift or invalid inputs stops added manipulation.
The old `pose2_yz_velocity_gain` and `pose2_yz_speed_limit_m_s` parameters are
removed. Legacy XYZ center-force gains do not set pose-6 manual 5F PD gains.

Position error updates every 10 ms with the existing 20 ms velocity filter;
force calculation runs in the 5 ms target loop. Correction continues after
ordinary angular stopping, independently of rotation-fit RMS. Real object
movement can differ because rolling/slip and fingertip geometry are unobserved.
Physical performance is not yet verified.

### YZ diagnostics and focused console log

The panel reads `YZ position PD · X via regrasp`. `PD correction` shows the
current (clipped) correction magnitude and signed Y/Z components. It is not
an accumulated displacement. `LIMITED_POSITION_ERROR` / `CLAMPED` indicates the
instantaneous 8 mm error clip. Other bounds are `LIMITED_NET_FORCE`,
`LIMITED_JOINT_TORQUE`, `LIMITED_JOINT_RATE`, `LIMITED_IK_STEP` and
`LIMITED_GRASP_BUDGET`. Force/joint limits take display priority.

Rotation budget min is a large numeric card retaining the smallest forward-drive
budget during the command, including after stop. It resets on a new command. During active rotation,
a torque-bound reduction appends `ROT_LIMIT joint_f_j`; other reductions report
FORCE or GRASP_BUDGET. The live allocation fraction remains in the console as `budget`, with the
remembered value as `minBudget`. Stopped frames no longer misleadingly report
100% merely because requested rotation is zero.
Same-geometry model checks can show direction-dependent headroom because
ordinary grip torque adds to rotation in one direction and subtracts in the other.

Torque maxima include allocated YZ torque, its final-command delta after
limits, final motor command and encoder speed, with joint names. `20 joint
values` expands signed joint-aligned values. `Ring · joint_4_1` shows grasp
J.T F, YZ increment, final command without/with YZ, IK delta-q and encoder speed.
`Adds/Opposes grasp component` compares command signs; it does not determine
contact pressing/release. The ring tip Y/Z contribution is a first-order FK
calculation for that joint, not predicted object motion.

`<debug_topic>/yz_hold_diagnostics` uses standard Float64MultiArray at 20 Hz:
`[time_s,active,velocity_valid,JointState_callback_age_s, allocated[20],
YZ_command_delta[20], final_command[20], filtered_qdot[20],
PD_y_m,PD_z_m,PD_limit_m,0,0,PD_clamped,
ring_grasp_tau,ring_dy_dq,ring_dz_dq,ring_delta_q]` (94 values).
The two zero slots retain wire compatibility with removed velocity targets.
The frontend accepts older 84/90-value packets with unavailable missing fields.
Joint arrays use `joint_1_1` through `joint_5_4`, Nm and rad/s; ring derivatives
use m/rad. Command delta removes only YZ hold, reapplies policy/final actuator
limits, and keeps current rotation/compensation fixed. It is not measured torque.
Missing velocity or callback age >=100 ms shows Unavailable; snapshots older
than one second show STALE. Callback age is receipt age, not sensor latency.

Old grasp/pinky/Teaching bulk console dumps are removed. One `[YZ]` line runs
every `log_dt` (default 0.25 s) during pose-6 5F with a reference, reporting
phase/status, YZ error, instantaneous PD correction, joint-aligned torques and
speed, plus the focused ring comparison. Warnings/errors and zero-effort
shutdown remain visible; ordinary controller events use ROS DEBUG.

Rebuild/restart the controller and refresh the UI. This change reuses the
standard diagnostic topic; no interface rebuild or rosbridge restart is needed.

### Manual 5F ALPHA-dependent additional angular drive

Pose-6 manual 5F preserves its original angular P at ALPHA <=3 and adds drive
only for grip above that reference:

`gain_scale = 1 + pose2_rotation_alpha_gain_slope * max(0, alpha1/reference_alpha - 1)`

`relative_rotation_alpha1_reference=3.0` and
`pose2_rotation_alpha_gain_slope=0.5` give 1x at ALPHA 3, 1.5x at 6 and
1.6667x at 7. The relationship is continuous at the reference. The slope was
reduced from 1.4375 after torque redistribution made rotation too strong;
ALPHA 7 angular P is approximately 43% lower, while ALPHA 3 is unchanged. The old global
`pose2_rotation_drive_gain_scale` parameter is removed. The legacy direct
rotation exponent parameter remains unchanged on its separate path.

This is a tuned load-dependent gain, not identified physical friction.
Angular D uses the same ALPHA factor as P, preserving the reference P/D ratio:
ALPHA 3 keeps D=0.05; ALPHA 7 uses D=0.08333. YZ PD, ordinary grasp,
goal/timeout and force/torque caps are unchanged. The nominal 5F stationary 15-degree full-reference moment is
0.524 Nm at ALPHA 3 and 0.873 Nm at ALPHA 7 before fit/force/torque limits,
assuming all five leverages exceed the minimum radius. If Rotation budget is
exhausted, gain cannot create headroom. Restart only the controller; physical
performance and overshoot remain unverified.


### Redistribute rotation when a joint restricts one direction

Pose-6 manual 5F first tries the original balanced minimum-norm rotation field.
Only when torque budgeting scales it down, a single weighted allocation is
tried. Each finger weight comes from its available signed joint-torque fraction
(squared, floored at 0.05), so all five contacts remain involved. Weighted
centering/inertia preserve zero net rotation force and the requested axial
moment. Ordinary grasp and YZ hold requests are untouched, and the same force/
joint-torque bounds are reapplied. The candidate is accepted only if delivered
axial moment improves. This is a bounded heuristic allocation, not an optimal
contact planner; it never raises actuator limits.

The fallback is disabled during braking and rejects a force field that would
make angular D add energy under the observed FK velocities. Already-feasible
commands retain their original forces, preserving the working direction.
Status/log marks `ROT_REDISTRIBUTED F5` when finger 5's rotation contribution
has been reduced (its grasp remains). The marker persists until the next
rotation command. Model-only initial-pose checks at ALPHA 7 under the prior higher drive improved
positive budget from about 21% to 97%, with pinky J1 below its 0.5 Nm bound; negative
rotation stayed unchanged. Physical contact/rolling behavior is unverified.
Restart controller and refresh UI; no ROS schema/rosbridge change is required.


High-ALPHA angular damping now follows the same load gain as angular P, during
both rotating and controlled braking. This follows a high-ALPHA FK overshoot /
brake-timeout report; actual object overshoot was not visually confirmed.
Initial zero-speed drive is unchanged, and ALPHA <=3 retains its original PD
profile. P is still latched off during braking and the existing damping-power
checks and brake timeout remain. No position integral is added. Physical
performance and contact/rolling-estimator accuracy still need validation.
