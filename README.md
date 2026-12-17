# Roban 人体跟随

本包在 Ubuntu 20.04 / ROS Noetic 的 Roban NUC 上处理 D435 RGB-D 数据。YOLOX-Nano 检测人体，ByteTrack 关联轨迹，躯干区域的有效深度中位数给出距离。`observe`、`live` 和 `field_test` 共用感知处理链。默认运行 `observe`。

## 在 Roban 上部署

在机器人本机执行以下命令。若 `src/roban_person_follower` 已是本项目的检出，使用 `git -C src/roban_person_follower pull --ff-only` 更新。

```bash
source /opt/ros/noetic/setup.bash
cd ~/robot_ros_application/catkin_ws
git clone https://github.com/Wuwhile/roban_person_follower.git src/roban_person_follower
python3 -c 'import cv2, numpy, scipy, onnxruntime; print(onnxruntime.get_available_providers())'
catkin_make --pkg roban_person_follower
source devel/setup.bash
rosrun roban_person_follower download_model.py
```

依赖 ROS 的 `rospy`、`message_filters`、`nodelet`、`image_proc`、`depth_image_proc`、`sensor_msgs` 和 `std_msgs`，以及 Python 的 NumPy、SciPy、OpenCV 和 ONNX Runtime。现场环境记录的 ONNX Runtime 版本为 1.16.3。权重下载工具使用 [Megvii 的 YOLOX-Nano 发布文件](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx) 并校验 SHA-256。若真机无法访问 GitHub，可从有网络的机器下载后复制到真机，再通过 `model_path:=/absolute/path/yolox_nano.onnx` 指定权重。

## 启动与监控

使用机器人现有的 ROS Master 和 D435 驱动。先确认两路图像、两路 `CameraInfo` 正常发布，彩色与深度光学坐标系间的 TF 可用。默认话题和阈值见 `launch/follower.launch` 及 `config/follower.yaml`。

```bash
roslaunch roban_person_follower follower.launch
```

在另一个已载入相同 Catkin 环境的机器人终端中执行命令。启动后默认待机，收到 `start` 才开始决策。`stop` 保留选中的目标 ID 并回到待命，`end` 释放目标。

多人同框时，初次锁定优先选择画面中央 20% 宽度内、人体框中心最接近画面中心的一人。中央没有合适目标或与中心等距时停车。真机模式初选时连续核对 3 帧。视频绿框上的 # 是本次锁定的目标 ID，T 是 ByteTrack 轨迹 ID。运动节点和控制台使用目标 ID。日志的 locked_id 是锁定目标，raw_id 是最近一次关联的轨迹，visible_ids 是当帧可见轨迹，reid_score 是当帧候选人与三份参考特征的余弦相似度中位数，reid_min 是最低分。reference_count 和 enrollment 记录采集数量及状态。

短时遮挡沿用 60 帧缓冲，最多 2.5 秒。同一轨迹恢复时核对连续 3 帧的外观、位置和有效深度。持续可见时保留原有深度保护，丢失时不按预测位置行走。

启用 OSNet 后，先让目标在画面中间站定，左右留出空隙，等画面显示 ReID 3/3 再离开。采集时 depth 表示测距无效，crop 表示需要更清晰完整的人体框，overlap 表示旁人的框与目标重叠，sampling 表示正在采样。系统从已确认的目标框采集 3 份间隔至少 0.12 秒且彼此相似的特征。采集未完成时，如果新画面与早期样本差异太大，会从新画面重新开始。采齐后特征固定在内存中，释放目标会清除特征。

离开画面后最长等待 15 秒，未采齐特征时仅保留 2.5 秒的原轨迹恢复。新轨迹或超过 2.5 秒才返回的旧轨迹都需要有效深度和相近的躯干颜色。同框的另一个轨迹须连续 5 帧与原目标分离、深度有效，才标记为旁人。已确认的同框旁人不能接替目标。对短暂同框后单独出现的候选人，额外要求衣着分区与两区深度持续通过核对，至少确认 5 帧。画面里只有一个新候选人且与已知旁人分开时，可以核对其身份。多个未知候选人、遮挡或身份不明时暂停恢复。

常规确认要求每帧与三份参考特征的相似度都达到 0.78。用三份分数的中位数做多帧判定，相邻采样间隔不超过 0.20 秒。连续 5 帧达到 0.84 时直接确认。若分数有小幅波动，最近 7 帧中至少 5 帧（含当前帧）达到 0.82，且至少 1 帧达到 0.84。换人、位置突变、衣着不符或深度无效都会重新计数。匹配成功后，已开启的持续跟随会按原有运动检查恢复。相似衣着仍有误配风险，首次试验只开启识别，核对绿框和编号。超时请停止跟随、待步态停止后释放目标，再重新开始识别。

针对低机位只拍到部分身体的情况，采集特征时还会记录目标框上、下两个区域的颜色中位数。在首次锁定采齐特征后的 5 秒内，若原轨迹一直独自可见且未中断，会补采 0.90 米以外的清晰衣着样本。首次丢失或多人干扰后不再更新。只有单人入镜、两区有明显明暗差、两区颜色分别与参考一致时，才使用额外的 9 帧复核（画面显示 match n/9）。每帧最低相似度须达到 0.70，中位数须达到 0.78。9 帧中至少 7 帧含当前帧的中位数达到 0.80，至少 1 帧达到 0.83，且 9 帧平均达到 0.81。仍要通过深度、躯干颜色、时序和位置检查。上衣或裤子颜色相近并不能单独确认身份。

在 live 和 field_test 中，进入 ByteTrack 前会排除躯干深度无效、画面占比或宽高比异常、局部明显过近的框。较大的遮挡会使本帧暂停选人和跟随，提示 view_obstructed。无有效距离的检测不会建立锁定或更新原目标。短暂遮挡结束后，原轨迹需要 3 帧有效观测。原编号在明显不同的位置重新出现时，可以提前进行身份复核。单侧触边的框只有在保留足够可见面积、上衣和下装匹配且两区测距可靠时，才可用于找回目标，不能用于初始特征采集。

如果只看到一个候选人，衣着分区匹配、两区深度稳定且相差不超过 0.22 米，则允许快速复核。每帧三份参考特征的最低分须达到 0.75。连续 3 帧中位数均达到 0.85，或连续 6 帧中位数均达到 0.78 且平均达到 0.80、最高达到 0.81、末帧达到 0.79 时确认。CSV 的 match_method 记录恢复方式，clear_frames 记录正在复核的清晰帧数。超时仍需人工重新选人。

OSNet 是可选模型。开发机安装 onnx==1.18.0 后，在项目根目录运行 PYTHONPATH=src python3 scripts/prepare_reid.py --output osnet-person.onnx。脚本下载并校验 [OSNet x0.25 MSMT17](https://huggingface.co/anriha/osnet_x0_25_msmt17/blob/main/osnet_x0_25_msmt17.onnx)，将批次调整为 1。把结果放在机器人 ~/.ros/roban_person_follower/models/osnet-person.onnx 后重启感知节点。设置私有参数 enable_reid 为 false 可关闭。模型缺失、校验失败或参考特征不足时，只允许短期原轨迹恢复。

```bash
rostopic echo /person_follower/status
rostopic pub -1 /person_follower/command std_msgs/String "data: 'start'"
rostopic pub -1 /person_follower/command std_msgs/String "data: 'stop'"
rostopic pub -1 /person_follower/command std_msgs/String "data: 'end'"
```

`/person_follower/target` 给出当前目标框、轨迹及深度有效性。`/person_follower/status` 给出启动模式、决策、停止原因和相机到决策发布的延迟。`/person_follower/debug_image` 在校正后的彩色图中标注所有当前确认轨迹并高亮选中目标。使用真机现有的 `web_video_server`，将 `ROBAN_HOST` 替换为可 SSH 登录的机器人地址，并在电脑上执行以下命令。8080 是服务默认端口，若真机改过端口，使用实际值。

```bash
ssh -NT -L 127.0.0.1:18080:127.0.0.1:8080 lemon@ROBAN_HOST
```

浏览器打开 `http://127.0.0.1:18080/stream_viewer?topic=/person_follower/debug_image`。

## 阶段一现场验收

1. 在 `observe` 里发送 `start`。让单名参与者保持在相机视野内，从正面走到左右两侧后回中。应依次看到对应转向与保持。
2. 让参与者在画面中央先远离至 1.7 m 以上，再靠近到 1.3 m 以内。画面应显示 `forward`、`hold` 和 `stop / too_close`。让参与者短暂离开并返回，核对 `target_lost` 和恢复后的决策。
3. 在近 1.5 m 处让参与者居中站定，沿相机前向用卷尺量相机到胸前的距离。在一段稳定的 CSV 记录中取 `distance_m` 中位数，记下时间段、卷尺读数、测距中位数和绝对误差。
4. 用 `stop` 结束决策。打开启动时打印的日志路径，默认位于 `~/.ros/roban_person_follower/logs/`。运行 `rosrun roban_person_follower summarize_run.py <本次CSV>` 得到有效决策帧率、延迟中位数与 P95。CSV 的 `frame` 行记录处理后的决策，`command` 和 `watchdog` 行记录独立停机事件。延迟止于 ROS 决策发布。
5. 用 `mode:=live` 和默认禁用运动的配置，可预演阶段二决策。

若程序进入 `frame_timeout`，先分别核对 `/person_follower/rectified_color` 和 `/person_follower/depth_registered/image_rect` 的频率、帧时间戳及尺寸，再检查两路 `CameraInfo` 和 TF。对齐节点保留原深度时间戳，配对容差初值为 25 ms，帧超时为 0.5 s。

## 阶段二受监督跟随

`mode:=field_test` 用于现场人工看护的持续跟随实测。实测沿用头部归中和原厂 BodyHub，`GetFollowHeadFeedback` 和避障走廊标定均为可选。这个模式下由现场操作员观察行走路径并值守实体急停，软件使用 RGB-D 目标距离进行定距控制，继续检查目标身份、感知新鲜度、步态反馈和停机状态。网页显示「现场实测 · 人工看护」。

当前 Roban 真机用的测距校正备份在 `config/site-depth-preview.yaml`。部署到原标定机器人时可将它复制到下面的路径。若控制台已单独运行，直接启动跟随节点。第一版走测使用 `0.95–1.08 m` 保持区间，可在网页点「约 1 米」并应用。

```bash
roslaunch roban_person_follower follower.launch mode:=field_test enable_motion:=true \
  depth_profile:="$HOME/.ros/roban_person_follower/site-depth-preview.yaml"
rostopic pub -1 /person_follower/command std_msgs/String "data: 'start'"
rostopic pub -1 /person_follower/motion_command std_msgs/String "data: 'arm'"
```

使用网页的「停止跟随」或向运动话题发送 `stop` 结束跟随。实体急停在现场操作。下面的标定流程用于带自动障碍停车的 `live` 模式。

`observe` 保持阶段一输出。`live` 默认显示阶段二的头身和障碍判断，默认配置禁止发步。真机运动需要实测后的配置 `field_calibrated: true`、显式 `enable_motion:=true` 和操作员的 `arm_once` 或 `arm`。选择空旷平整场地，并让现场操作员值守实体急停。软件急停命令用于功能验证。

### 现场标定

1. 在观察模式、机身直立及头部机械归中时，让参与者分别站在正前方约 1.1、1.5、2.0 m，沿镜头前向实测到胸前并记录绿框距离与决策。核对过近停车、带内保持、远距离前进。读数误差足以改变判断时，先检查对准和绿框内采样区域。
2. 测量镜头离地高度及镜头相对于机身中心向前的偏移。让镜头前的水平地面空净，用 `rosrun roban_person_follower mount_survey.py --height 实测米数` 估算光轴俯角。以多帧一致的地面为准，确认镜头朝向机身正前方。
3. 复制 `config/motion.yaml` 到现场配置，填写高度、前向偏移、光轴俯角，并用软障碍在机身正前方验证深度覆盖和停车线。确认 `head_yaw_sign`、`gait_yaw_sign` 和保守步幅后，将 `field_calibrated` 设为 `true`。配置示例的尺寸和俯角是预演参数。

当配准到彩色图后的视野裁掉近处障碍走廊时，可在现场配置中设置 `obstacle_depth_source: raw`，用 D435 原始深度和其内参检查走廊。人体距离继续使用配准深度，人体方位使用彩色相机内参。对原始深度重新做安装标定，填写深度镜头相对机身中心的高度、前向偏移及侧向偏移。侧向偏移以机器人右侧为正。

```bash
rosrun roban_person_follower mount_survey.py --height 0.64 \
  --depth-image /camera/depth/image_rect_raw --depth-info /camera/depth/camera_info
```

阶段二仅在头部归中并满足深度走廊覆盖时允许步态。障碍判断使用机身前方的三维限域，最近的可见地面和被遮挡区域仍取决于安装位置，请在现场标出软障碍试验范围。

### 人体测距校正

卷尺对照发现系统偏差时，可通过 `depth_profile:=/absolute/path/site-depth.yaml` 为三种运行模式加载同一份现场校正。YAML 字段为 `inverse_scale`、`inverse_offset_per_m`、`raw_min_m` 和 `raw_max_m`。用已知箱面距离、姿态和像素位置换算实际轴向深度，再拟合 `1 / (inverse_scale / raw_m + inverse_offset_per_m)`。上下限来自采样的原始深度范围，需用独立距离和工作俯角的人体样本验证。

现场可用 `near_points_m` 补充近距人体实测点，每个点为 `[原始深度, 校正距离]`，单位为米。近距点之间使用线性插值，首点位于 `raw_min_m`，末点接入反深度公式。

校正使用躯干区域的深度中位数，超出校正范围时目标深度无效，控制进入停车状态。原始深度障碍判断的几何与覆盖率仍按现场标定配置分别验证。可先在 `observe` 中核对校正后的距离及决策。

### 固定行走俯角

现场需要舵机固定俯角时，使用 [BodyHub 保角补丁](deploy/bodyhub-follow-pitch.patch)。补丁基于 Roban 的 `BodyHubNode.cpp`，厂商检出版本为 `d4ed3c089f54d8e7f7e34aff09b398bba4031298`，文件 SHA-256 为 `9d45002f25f0318bfdf6d77f4d204fdd4abc9f90df14c921dbb6c7a393615a0d`。在 BodyHub 包目录内，先用下列命令核对补丁与源文件，再在独立 Catkin 工作空间构建。

```bash
git apply --check /absolute/path/roban_person_follower/deploy/bodyhub-follow-pitch.patch
```

把 BodyHub 节点的私有参数 `follow_walk_pitch_deg` 与现场配置的 `walk_head_pitch_deg` 设为同一实测舵机工作角。两项默认均为 `0.0`。`camera_pitch_deg` 是该工作姿态下的光轴俯角，需单独标定。补丁读取俯仰和偏航舵机的实际位置。监督节点等待姿态稳定及新深度，并在进入步态前后和每次发步前核对头部读回。读回失败或超差时退出运动会话。

部署补丁前保留原厂二进制及启动配置。先取走廊空场和软障碍样本，验证工作俯角和进入行走姿态后的视野，再核对人体测距和跟随决策。现场通过后才把 `field_calibrated` 设为 `true`。

### 足压与支撑侧排查

在原厂 BodyHub 源码或已应用保角补丁的源码上，可以叠加 [足压记录补丁](deploy/bodyhub-walking-fsr-trace.patch)。构建前用 `git apply --check` 检查补丁。运行时有订阅者才发布 `/MediumSize/BodyHub/WalkingFsrById`，每组格式为 `[传感器 ID, 通道 0, 通道 1, 通道 2, 通道 3]`。数据取自行走期间原有的一次足压读取，左右映射和步态控制沿用原厂行为。

```bash
rosbag record -O foot-pressure-trace.bag \
  /MediumSize/BodyHub/WalkingFsrById /stepPhase /contactState /gaitCommand \
  /MediumSize/BodyHub/WalkingStatus
```

用固定机位的脚部录像确认实体支撑脚，再对照同一时刻的原始 ID 和接触状态。单脚接触标签反映驱动的当前映射，原始 ID 记录可用于核对实体对应关系。

### 行走关节回读

在足压记录补丁之后，可叠加 [关节回读补丁](deploy/bodyhub-walking-joint-trace.patch)。原厂行走话题 `/joint/angle/measure` 使用步态计算值。`/MediumSize/BodyHub/WalkingJointRawTrace` 从舵机读取 `Present_Position`，并同时记录刚下发的目标位置。每条记录包含 `[舵机 ID, 目标刻度, 实际刻度, 读取耗时（微秒）, 读取前已用周期时间（微秒）]`。

行走且有订阅者时，驱动在原有步态写入后轮询 ID 1、7、6、12，每次最多读一个，采样间隔至少 32 毫秒。总线忙或周期余量不足时跳过。一次读取失败或超过 3 毫秒后，本次节点运行期间停止回读。回读只用于诊断，步态控制仍使用原有数据。分析时应同时检查读取耗时和步态时序。

```bash
rosbag record -O walking-joint-trace.bag \
  /MediumSize/BodyHub/WalkingJointRawTrace /MediumSize/BodyHub/WalkingFsrById \
  /stepPhase /contactState /gaitCommand /MediumSize/BodyHub/WalkingStatus
```

### 启停与验收

在机器人端结束同名观察 launch 后，以现场配置启动受监督 `live`。SSH 断开不应结束监督节点，部署时优先使用现场可持续监控的终端或会话。

```bash
roslaunch roban_person_follower follower.launch mode:=live enable_motion:=true motion_profile:=/absolute/path/site-motion.yaml
rostopic pub -1 /person_follower/command std_msgs/String "data: 'start'"
rostopic pub -1 /person_follower/motion_command std_msgs/String "data: 'arm_once'"
```

`arm_once` 最多发一步，确认一个行走周期结束后自动停步并释放控制权。持续跟随用 `arm` 开始，会一直保持到操作员停止或检测到异常。开启 `continuous_forward` 时，直行根据 BodyHub 的步态请求补步，每次重新核对目标、距离和深度走廊。接近保持区间时先停止补步，等已发步态结束，再根据新读数判断是否需要单步微调。原地转向仍逐步确认。`stop` 退出运动，`estop` 锁存软件急停，`reset_estop` 在 BodyHub 安全待机时解除锁存。相机断流、障碍挡住或控制异常时停止并释放。

示例运动配置用 `head_tracking: false` 保持头部偏航归中，俯仰使用行走配置。`yaw_tolerance_deg` 和 `yaw_hysteresis_deg` 决定转向的进入角与退出角，示例分别为 7.5° 和 4.5°。偏角持续 `turn_delay_s` 后，待已经接收的步态完成，再以 `turn_step_deg`（示例为 4°）转向。回正时如果 BodyHub 仍在请求下一步，可以继续补步。每次转向结束后用新图像决定是否前进。使用头部先跟踪的场地配置可设 `head_tracking: true`。

同一 `arm` 会话内，目标过近时停步并保留跟随，离开保持区间上限后根据新画面重新跟进。锁定的人从画面里消失时立即暂停补步。从最后一次有效深度起，若原轨迹在 `target_depth_grace_s`（默认 0.25 秒）内恢复且满足行走条件，可继续补步。达到时限后，即使本次检查已看到原轨迹，也要先站定，等姿态稳定后的新画面再判断是否起步。目标消失会清除转向计时，重现后需重新确认偏转方向。已站定且同一轨迹仍可见时，可以等待目标深度恢复。行走中的深度失效超过该窗口会退出会话。目标更换或通道被挡时退出运动会话。

当前试测配置将 `forward_yaw_max_deg` 和 `arc_limit_deg` 都设为 0。直行不叠加偏航，持续偏离时先收步，再原地转身。固定头部的持续跟随中，BodyHub 确认上一次转向结束后，若新画面里同一目标仍在同侧、偏角持续超过 7.5° 且距离超过保持区间上限，连续确认 `repeat_turn_confirm_s`（0.20 秒）后可再次原地转 4°。相邻采样不能间隔超过 0.12 秒，发步前还要复核最新画面和步态请求。换边、回中、目标或深度丢失会取消快速续转。首次转向和恢复直行保留原确认流程。设置 `repeat_turn_confirm_s: 0` 可关闭快速续转。

试测配置的直行步长为 2.5 厘米，接近目标时缩至 2 厘米。以 0.95–1.08 米保持区间为例，从远处接近至 1.23 米时切换为短步，目标再次远离至超过 1.305 米时才恢复长步。`stop_lookahead_s` 用近期有效深度估计接近速度，预计进入保持区间前提前停止补步，并为 BodyHub 已接受的步态保留余量。实际收步时间由 BodyHub 决定。

可选弧线模式默认关闭。启用正值 `forward_yaw_max_deg` 与 `arc_limit_deg` 后，连续直行已收到行走反馈且头部跟踪关闭时，若偏角超过转向进入阈值（示例为 7.5°）但不超过 `arc_limit_deg`，可先连续发最多 3 步弧线纠偏。每步不超过接近步长和 2 厘米，偏航仍受 `forward_yaw_max_deg` 限制。预测停车距离须高于保持区间上限至少 12 厘米，并在发步前复核。日志中的 `(arc)` 标记这类步态。持续偏离或偏角过大时按原流程收步并原地转向。转身站稳后重新评估方向。设 `arc_limit_deg: 0` 可关闭这项优化。

进入行走姿态时，运动线程可能等待 BodyHub 数秒。此时相机仍在更新；深度宽限期按同一目标最后一次有效测距的采样时间计算。缺失帧不会刷新时间，准备阶段的读数不能代替姿态稳定后的新帧授权发步。连续跟随尚未发出第一步、同一目标的深度在宽限期内开始缺失并持续超时时，先确认站定。姿态稳定后，须收到至少 0.25 秒的连续有效测距（相邻采样间隔不超过 0.15 秒），才允许重新准备一次。再次超时、站定失败、已发步后发生深度超时，均退出会话。

`start_lookahead_s` 在同一目标远离时允许提前进入行走准备姿态，目标实际越过保持区间上限后才可发步。步态确认结束后，`walking_ready_hold_s` 允许短时保留行走就绪。若这时目标离开保持区间且 BodyHub 恢复请求，直接续步。步态请求未恢复时，节点站定后重新进入行走姿态。上述预测和就绪保留参数设为 0 可关闭，`arm_once` 仍按单步流程运行。

持续跟随已收到行走开始反馈、但等待该段结束超时，可在同一会话内恢复一次。节点先向 BodyHub 申请停步，确认回到 `ready` 后，再等待同一目标的新画面和新步态请求。停步无法确认、目标丢失或再次超时会退出会话。诊断日志记录超时附近的 `WalkingStatus` 和步态请求。

```bash
rostopic echo /person_follower/motion_status
rostopic pub -1 /person_follower/motion_command std_msgs/String "data: 'arm'"
rostopic pub -1 /person_follower/motion_command std_msgs/String "data: 'stop'"
rostopic pub -1 /person_follower/motion_command std_msgs/String "data: 'estop'"
rostopic pub -1 /person_follower/motion_command std_msgs/String "data: 'reset_estop'"
```

按路线记录短距离启动停车、持续偏离后机身转向、直行和定距保持、软障碍停车、目标丢失和急停。启用头部跟踪时还应核对头部跟踪和转身前的头部归中。`motion-*.csv` 记录进入步态、发步、周期结束、停车原因和停止回读结果。发生 `stop_unconfirmed` 时，现场使用实体急停，再检查 BodyHub 状态。正常停步后验证机器人实地站稳。

运动会话临时暂停该机现有的五个步态发布进程，语音、SLAM 和遥控在窗口内也暂停。确认 BodyHub 释放控制权后恢复，观察流可继续运行。改变步态发布拓扑后，应重新核对控制权方案。若监督进程异常退出，在现场确认停稳、BodyHub 已回到未认领的 `preReady`，再用 `rosrun roban_person_follower supervised_motion_node.py --recover-sources` 根据日志核对进程标识并恢复。

## 网页控制台

如需在网页按需连接步态节点，可在机器人端使用以下启动方式。先结束此前的同名跟随 launch。以下配置用于现场人工看护，操作员须观察路径并值守实体急停，未启用自动障碍停车。

```bash
roslaunch roban_person_follower follower.launch mode:=field_test dashboard:=true \
  enable_motion:=true defer_motion:=true \
  depth_profile:="$HOME/.ros/roban_person_follower/site-depth-preview.yaml"
```

在「当前状态」点击「连接步态节点」。系统检查 BodyHub 未被占用且处于 preReady 后进入待机，不申请控制权或发步。识别可以在连接前单独使用。连接前的跟随指令不会排队执行。连接成功后仍须锁定目标，并单独点击「跟随一次」或「开启持续跟随」。停止跟随保留连接，刷新网页同步当前状态。重启上述 launch 后需重新连接。

默认观察模式不启动步态节点。带标定的 live 模式也支持 defer_motion:=true，仍需正常启用运动和完成标定。原有未设置 defer_motion 的启动方式不变。

构建并加载 Catkin 工作空间后，可以随跟随节点启动控制台，或为已运行的新版跟随节点单独启动控制台。

```bash
roslaunch roban_person_follower follower.launch dashboard:=true
roslaunch roban_person_follower dashboard.launch
```

两条命令任选其一。第一条默认使用观察模式。真机已有跟随节点时使用第二条，避免重复启动同名节点。控制台只监听 Roban 本机 `127.0.0.1:8090`。在自己的电脑建立 SSH 隧道，再打开 [Roban 控制台](http://127.0.0.1:8090/)。

```bash
ssh -N -L 8090:127.0.0.1:8090 lemon@ROBAN_IP
```

控制台的「行走步幅」显示当前直行和接近步幅（厘米）。停止跟随并等步态回到待机后，可分别输入 0.5–5.0 厘米的步幅，接近步幅不能大于直行步幅。两者相同即全程匀步。预设只填入数值，点击「应用步幅」后才对本次运行生效。调整不会启动行走，重启后从运动配置重新加载。输入范围是程序限制，真机稳定性需要在现场逐步验证。

网页展示带标注的相机流、目标距离和轨迹、感知延迟、决策和步态状态。停车下限与前进上限之间为保持区间。可点击「约 1 米」填入 `0.95–1.08 m`，再应用到本次运行。应用新距离会结束当前运动会话，之后须重新启用。重启时从跟随节点的启动参数重新加载距离。

以 `field_test` 或 `live` 启用真机步态后，在网页「开始识别」并锁定目标。「跟随一次」要求当前目标距离有效且高于停车下限，最多执行一个步态。目标过近或深度无效时均可「开启持续跟随」。机器人原地等待，直到同一目标距离有效且满足启动条件。「停止跟随」结束运动并保留识别，「停止识别」同时结束识别与运动。

## 本地验证

在源码根目录执行。普通单元测试使用合成输入。从环境变量提供官方权重和一张含人体的照片后，同一套测试会额外运行真实 CPU 推理。`ROBAN_TEST_MODEL` 和 `ROBAN_TEST_IMAGE` 均可使用绝对路径。运行本地测试需要 NumPy、SciPy、OpenCV 与 ONNX Runtime。

```bash
export PYTHONPATH="$PWD/src"
python3 scripts/download_model.py --output logs/yolox_nano.onnx
curl -fLsS https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg -o logs/bus.jpg
export ROBAN_TEST_MODEL="$PWD/logs/yolox_nano.onnx"
export ROBAN_TEST_IMAGE="$PWD/logs/bus.jpg"
python3 -m unittest discover -s tests -v
```

ByteTrack 使用 [上游提交 d1bf019](https://github.com/FoundationVision/ByteTrack/tree/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99) 的 Python 跟踪器。输入适配为 NumPy，以 NumPy 和 SciPy 实现两轮 IoU 关联，沿用上游的卡尔曼滤波与轨迹管理。上游许可证见 `src/roban_person_follower/bytetrack/LICENSE`。
