from mpi4py import MPI
import time
import numpy as np
from datetime import datetime
import os
import dolfinx.log

class _Timer:
    """进程启动计时器 (仅 rank 0 有效)。"""
    def __init__(self):
        self._start = time.time()
        self._dt_min = 1e-5

    @property
    def elapsed(self):
        return time.time() - self._start

    @property
    def dt_minimum(self):
        return self._dt_min


_timer = _Timer()


class TimeManager:
    def __init__(self, total_time, total_steps, fps=10):
        self.total_time = total_time  # 总时间T
        self.total_steps = total_steps  # 总步数
        self.fps = fps  # 每秒帧数
        self.time_per_step = total_time / total_steps  # 每步时间
        self.step_interval = max(1,int(total_steps / (fps * total_time)))  # 计算多少步输出一次

    def should_output(self, current_step):
        # 判断当前步是否是输出步
        if current_step > self.total_steps - 1:
            raise ValueError("当前步数超过总步数。")
        if current_step % int(self.step_interval) == 0:
            return True
        if current_step == self.total_steps - 1:
            return True
        return False


# AFSI_OFFLINE=1：完全不连网（swanlab、实验计数器都跳过）。联网失败时也自动降级，
# 避免 rank 0 异常而其余 MPI 进程无限等待。
_SWANLAB_ON = os.environ.get("AFSI_OFFLINE", "0").lower() in ("0", "", "false", "no")


def swanlab_init(project_name, experiment_name, config, api_key="VBxEp1UBe2606KHDM9264", host='https://swanlab.cn'):
    global _SWANLAB_ON
    if not _SWANLAB_ON:
        return
    if (MPI.COMM_WORLD.rank == 0):
      try:
        import swanlab
        swanlab.login(api_key=api_key, host=host, save=True)
        swanlab.init(
            project=project_name,
            # workspace="deepheart",
            experiment_name=experiment_name,
            description="心肌分区域灌注模型",
            public=True,
            tags=["dolfinx", "dynamic", "hyperelastic", "swanlab"],
            config=config,
        )
      except Exception as exc:  # 无网络 / 服务不可用：降级为不记录
        print(f"[afsic] swanlab disabled: {exc.__class__.__name__}")
        _SWANLAB_ON = False



def swanlab_upload(current_time, data_log_1, **params):
    data_log = {}
    data_log["time"] = current_time
    data_log["timecost"] = _timer.elapsed
    params = params or {}
    data_log.update(params)
    data_log.update(data_log_1)
    if _SWANLAB_ON and (MPI.COMM_WORLD.rank == 0):
        try:
            import swanlab
            swanlab.log(
                data_log, step = int(1+current_time/_timer.dt_minimum)
            )
        except Exception:
            pass


home_dir = os.path.expanduser("~")
output_path = f"{home_dir}/afsi-data/"


def check_path(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"{path} 文件夹已创建。")
    else:
        print(f"{path} 文件夹已存在。")

def unique_filename(current_file_name, tag="normal"):
    check_path(output_path)
    note = os.path.splitext(current_file_name)[0]
    file_id = (
        f"{output_path}{note}/{tag}/"
        + datetime.now().strftime("%Y%m%d-%H%M%S") 
        + "/"
    )
    check_path(f"{output_path}{note}/{tag}/" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    return file_id

# 每个实验的名称都是唯一的
def get_project_name(project_name):
    url = "https://api.pengfeima.cn/simcardiac/counter"
    headers = {
        "X-API-Key": "B6IPZQJW5K3TRB9L7ABIMC3UOJR0AY3H"
    }
    params = {"project": project_name}
    if not _SWANLAB_ON:
        return f"{project_name}-offline"
    try:
        import requests
        response = requests.get(url, headers=headers, params=params, timeout=10)
    except Exception:
        return f"{project_name}-offline"
    if response.status_code == 200:
        data = response.json()["experiment"]
        return data
    else:
        return "d-b"


def log(message, log_level=dolfinx.log.LogLevel.INFO):
    """Log message only on MPI rank 0"""
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        dolfinx.log.log(log_level, message)


def pressure_waveform(t, period, amp, fast_ratio, waveform="sin"):
    """Return pressure at time t.

    Parameters
    ----------
    t : float
        Current time.
    period : float
        Waveform period.
    amp : float
        Amplitude.
    fast_ratio : float
        Fraction of period for fast phase (0 < fast_ratio < 1).
    waveform : str
        'sin' for symmetric sine; 'fast_open' for asymmetric piecewise linear.

    Returns
    -------
    float
        Pressure value at time t.
    """
    phase = (t % period) / period
    if waveform == "sin":
        return amp * np.sin(2 * np.pi * phase)
    if phase < fast_ratio:
        return amp * (phase / fast_ratio)
    else:
        return amp * (1.0 - (phase - fast_ratio) / (1.0 - fast_ratio))