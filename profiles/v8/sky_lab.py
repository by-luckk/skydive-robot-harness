"""Desktop-only single action station for fresh Skydive episodes."""

import concurrent.futures as cf
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)
from sky_motion import Servo, SkyPlan, Target
from sky_vision import translate

from catalog import SUITE
from sky_calibration import tcp_xyz, xy_to_wrist_pixel
from sky_link import Trial
from x5 import get_choice


def grid(rgb, pose=None):
    img = QImage(rgb.data, 640, 480, 1920, QImage.Format_RGB888).copy()
    p = QPainter(img)
    p.setFont(QFont("Menlo", 13))
    for u in range(0, 640, 40):
        p.setPen(QColor("#a9fbff"))
        p.drawLine(u, 0, u, 7)
        p.drawLine(u, 473, u, 479)
        if u % 80 == 0:
            p.drawText(u + 1, 19, str(u))
    for v in range(40, 480, 40):
        p.drawLine(0, v, 7, v)
        p.drawLine(632, v, 639, v)
        p.drawText(8, v + 4, str(v))
    if pose:
        x, y, _z = tcp_xyz(pose)
        try:
            u, v = map(round, xy_to_wrist_pixel(pose, x, y, 0))
            if 0 < u < 640 and 0 < v < 480:
                p.setPen(QColor("#21fdff"))
                p.drawLine(u - 12, v, u + 12, v)
                p.drawLine(u, v - 12, u, v + 12)
        except ValueError:
            pass
    p.end()
    return QPixmap.fromImage(img)


class Display(QWidget):
    def __init__(self, trials, goals, pool):
        super().__init__()
        self.trials, self.goals, self.pool = trials, goals, pool
        self.i = -1
        self.closures = []
        self.active = False
        self.setWindowTitle("RUA • X5 Isaac Lab")
        self.setStyleSheet(
            'QWidget{background:#0b1523;color:#dee9fb;font:17px "PingFang SC"} QLabel#title{font-size:24px;font-weight:bold;color:#b2f5d3} QLineEdit{background:#172943;border:2px solid #72c6f6;padding:9px;font:22px Menlo;color:white} QLabel#state {font:17px Menlo;color:#86e5fc} QLabel#note {color:#ffd998;font-size:19px}'
        )
        main = QVBoxLayout(self)
        self.title = QLabel()
        self.title.setObjectName("title")
        main.addStretch()
        main.addWidget(self.title)
        box = QHBoxLayout()
        self.imgs = []
        screen = QApplication.primaryScreen().availableGeometry()
        k = min((screen.width() - 70) / 1000, (screen.height() - 290) / 540, 1.85)
        for col, labels in enumerate(
            [["HEAD   /   640 × 480    ·    u →    v ↓"], ["L   左腕", "R   右腕"]]
        ):
            lane = QVBoxLayout()
            for label in labels:
                lane.addWidget(QLabel(label))
                a = QLabel()
                a.setFixedSize(
                    round(k * (660 if not col else 320)),
                    round(k * (495 if not col else 240)),
                )
                lane.addWidget(a)
                self.imgs.append(a)
            box.addStretch()
            box.addLayout(lane)
        box.addStretch()
        main.addLayout(box)
        self.state = QLabel()
        self.state.setObjectName("state")
        main.addWidget(self.state)
        main.addWidget(
            QLabel(
                "L / R    VIEW    AIM u v h    SNAP u v h    WRIST u v h    XY x y    Z z    D dx dy dz    TURN °    TILT °    F 合    G 开    HOME"
            )
        )
        self.note = QLabel()
        self.note.setObjectName("note")
        main.addWidget(self.note)
        self.entry = QLineEdit()
        self.entry.setPlaceholderText(
            "一轮一个动作，回车提交    ·    DONE 结束本题    STOP 放弃本题"
        )
        self.entry.returnPressed.connect(self.submit)
        self.entry.installEventFilter(self)
        self.entry.setMaxLength(96)
        self.entry.textEdited.connect(
            lambda s: self.t.log("edit", value=s) if self.active else None
        )
        main.addWidget(self.entry)
        main.addStretch()
        self.advance()

    def eventFilter(self, obj, e):
        if self.active and e.type() in (QEvent.KeyPress, QEvent.KeyRelease):
            self.t.log(
                "key",
                down=e.type() == QEvent.KeyPress,
                code=e.key(),
                text=e.text(),
                qt_ms=e.timestamp(),
            )
        return False

    def advance(self):
        self.i += 1
        if self.i >= len(self.trials):
            self.note.setText("本组结束  ·  请停止操作")
            self.entry.setEnabled(False)
            self.grab().save(str(self.t.root / "end.jpg"), "JPEG", 92)
            QTimer.singleShot(8000, self.close)
            return
        self.t = self.trials[self.i]
        self.count = 0
        self.active = True
        self.original = self.t.obs["vision"]["cam_head"]
        self.initial = self.t.obs
        self.command_steps = 0
        self.ref = self.original
        self.preview = SkyPlan(self.t.obs["state"])
        self.prev = ""
        self.title.setText(
            f"X5   /   {self.i + 1} of {len(self.trials)}     {self.goals[self.i]}"
        )
        self.t.log("present", goal=self.goals[self.i])
        self.draw()
        self.ready("新任务")

    def draw(self):
        obs = self.t.obs
        values = []
        self.pix = [grid(obs["vision"]["cam_head"])]
        for side in ("left", "right"):
            pose = obs["state"][side + "_ee_pose"]
            x, y, z = tcp_xyz(pose)
            g = obs["state"][side + "_gripper_width_m"] * 1000
            values.append(
                f"{side[0].upper()}   X{x:6.1f} Y{y:6.1f} Z{z:5.1f}  gap {g:4.1f} mm"
            )
            self.pix.append(grid(obs["vision"]["cam_" + side + "_wrist"], pose))
        self.state.setText("     |     ".join(values))
        for a, im in zip(self.imgs, self.pix):
            a.setPixmap(
                im.scaled(a.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )

    def shot(self, tag):
        self.grab().save(str(self.t.root / f"{self.count:02}-{tag}.jpg"), "JPEG", 93)

    def ready(self, detail):
        if self.count >= 50:
            self.note.setText(f"第50次已结束  ·  {detail}")
            self.shot("ready")
            self.t.log("ready", count=self.count, detail=detail)
            self.finish("limit")
            return
        self.note.setText(
            f"可输入   ·   {self.count} / 50     {detail}     已发送约 {self.command_steps} 步    青十字 = 夹爪正下方桌面点"
        )
        self.entry.setReadOnly(False)
        self.entry.setFocus()
        self.t.log("ready", count=self.count, detail=detail)
        QTimer.singleShot(25, lambda: self.shot("ready"))

    def submit(self):
        cmd = " ".join(self.entry.text().upper().split())
        if self.entry.isReadOnly() or not self.active or not cmd:
            return
        self.entry.setReadOnly(True)
        self.count += 1
        self.t.log("submit", cmd=cmd, count=self.count)
        self.prev = cmd
        self.note.setText(f"执行中   ·   {self.count} / 50      请等新画面")
        self.shot("busy")
        self.entry.clear()
        if cmd in ("DONE", "STOP"):
            self.finish(cmd)
            return
        tokens = cmd.split()
        if len(tokens) == 5 and tokens[0] in ("L", "R") and tokens[1] == "CHECK":
            arm = "LR".index(tokens[0])
            ik = self.preview.ik
            goal = ik.pose[arm].copy()
            try:
                if (goal == self.preview.home[arm]).all():
                    raise ValueError
                goal[:3] = [float(a) for a in tokens[2:]]
                Servo.start(ik, Target(arm, "CHECK", tuple(goal)), preview=True)
                self.ready("直线 IK 可达，未移动，未检查碰撞")
            except (ValueError, OverflowError):
                self.ready("直线 IK 不可达，未移动")
            return
        try:
            if (
                len(tokens) == 8
                and tokens[1] in ("MATCH", "ALIGN")
                and tokens[0] in ("L", "R")
            ):
                from sky_match import align_tcp, measure

                i = "LR".index(tokens[0])
                p = self.preview.ik.pose[i]
                coords = list(map(float, tokens[2:]))
                if tokens[1] == "MATCH":
                    x, y, dx, dy, angle = measure(
                        self.ref, *coords, reference=self.original
                    )
                    self.ready(
                        f"RGB 中心 {x:.1f},{y:.1f}　平移 {dx:.1f},{dy:.1f}　转角 {angle:.1f}°"
                    )
                    return
                x, y, turn = align_tcp(
                    p[:2], self.ref, *coords, reference=self.original
                )
                yaw = (p[5] + turn + 180) % 360 - 180
                msg = {"action": f"{tokens[0]} SLIDE {x:.2f} {y:.2f} {yaw:.2f}"}
            elif (
                len(tokens) in (6, 8)
                and tokens[0] in ("L", "R")
                and tokens[1] in ("SLOT", "DOCK")
            ):
                from sky_slot import stereo_slot

                side = "right" if tokens[0] == "L" else "left"
                x, y, z, angle = stereo_slot(
                    self.original,
                    self.initial["vision"]["cam_" + side + "_wrist"],
                    self.initial["state"][side + "_ee_pose"],
                    *map(float, tokens[2:6]),
                )
                yaw = angle + (-90 if tokens[0] == "L" else 90)
                if tokens[1] == "SLOT":
                    self.ready(
                        f"RGB 双目 {x:.1f},{y:.1f},{z:.1f}　垂直缝隙的偏航 {yaw:.1f}°"
                    )
                    return
                clearance, pitch = map(float, tokens[6:])
                msg = {
                    "action": f"{tokens[0]} POSE {x:.2f} {y:.2f} {z + clearance:.2f} {pitch} {yaw:.2f}"
                }
            elif len(tokens) == 6 and tokens[0] in ("L", "R") and tokens[1] == "LEVEL":
                from sky_match import surface_height

                side = "left" if tokens[0] == "L" else "right"
                h = surface_height(
                    self.ref,
                    self.t.obs["vision"]["cam_" + side + "_wrist"],
                    self.t.obs["state"][side + "_ee_pose"],
                    *map(float, tokens[2:]),
                )
                self.ready(f"RGB 双目平面估高 {h:.1f} mm")
                return
            elif len(tokens) == 6 and tokens[0] in ("L", "R") and tokens[1] == "HEIGHT":
                from sky_vision import vertical_height

                h = vertical_height(*map(float, tokens[2:]))
                self.ready(f"按同一竖直线两端估高 {h:.1f} mm")
                return
            elif len(tokens) == 6 and tokens[0] in ("L", "R") and tokens[1] == "HOLE":
                from sky_hole import hole

                x, y = hole(self.original, *map(float, tokens[2:5]))
                z = float(tokens[5])
                yaw = self.preview.ik.pose["LR".index(tokens[0]), 5]
                msg = {"action": f"{tokens[0]} POSE {x:.2f} {y:.2f} {z} 0 {yaw:.2f}"}
            elif (
                len(tokens) in (7, 8)
                and tokens[0] in ("L", "R")
                and tokens[1] == "TUBE"
            ):
                from sky_tube import tube

                x, y, yaw = tube(self.ref, *map(float, tokens[2:7]))
                if len(tokens) == 8:
                    msg = {
                        "action": f"{tokens[0]} POSE {x:.2f} {y:.2f} {float(tokens[7])} 90 {yaw:.2f}"
                    }
                else:
                    msg = {"action": f"{tokens[0]} SLIDE {x:.2f} {y:.2f} {yaw:.2f}"}
            elif len(tokens) == 7 and tokens[0] in ("L", "R") and tokens[1] == "NEST0":
                tokens[1] = "NEST"
                msg = translate(" ".join(tokens), self.t.obs, self.original)
            else:
                msg = translate(cmd, self.t.obs, self.ref)
        except ValueError:
            self.ready("指令或像素无效，可改用 AIM")
            return
        self.preview_msg = msg
        self.future = self.pool.submit(self.t.move, msg)
        QTimer.singleShot(60, self.poll)

    def poll(self):
        if not self.future.done():
            QTimer.singleShot(45, self.poll)
            return
        try:
            self.t.obs = self.future.result()
        except ValueError:
            self.ready(self.prev + " 未执行")
            return
        except (OSError, RuntimeError):
            self.finish("disconnect")
            return
        self.command_steps += len(self.preview.plan(self.preview_msg))
        if self.prev.endswith(" VIEW"):
            self.ref = self.t.obs["vision"]["cam_head"].copy()
        self.draw()
        self.ready("上次  " + self.prev)

    def finish(self, reason):
        self.active = False
        self.t.log("end", reason=reason)
        self.closures.append(self.pool.submit(self.t.finish))
        QTimer.singleShot(250, self.advance)

    def closeEvent(self, e):
        for t in self.trials[self.i if self.active else self.i + 1 :]:
            t.log("interrupted")
            self.closures.append(self.pool.submit(t.finish))
        e.accept()


def main():
    jobs = [s.split(":") for s in sys.argv[1:]]
    if not 1 <= len(jobs) <= 4:
        raise SystemExit("supply 1-4 run_id:task:layout arguments")
    goals = []
    for run, task, n in jobs:
        goals.append(SUITE[get_choice(task, 0, int(n)).task]["goal"])
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(Trial, run, task, int(n)) for run, task, n in jobs]
        trials = [f.result() for f in futures]
        if gate := os.environ.get("SKY_GATE"):
            print("standby", flush=True)
            while not Path(gate).is_file():
                time.sleep(0.4)
        app = QApplication([])
        app.setApplicationName("X5 Isaac Lab")
        window = Display(trials, goals, pool)
        window.showFullScreen()
        window.raise_()
        window.activateWindow()
        app.exec()
        for f in window.closures:
            f.result()


if __name__ == "__main__":
    main()
