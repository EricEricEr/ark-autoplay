"""首次运行公开数据初始化引导器：下载/缓存公开数据表并在本机生成轻量特征索引。

铁律：
1. 纯 Python + NumPy 实现，严禁导入 ``ark_core.datapipe``、``pyarrow`` 或 ``bridge``；
2. 禁止将个人路径或项目数据默认写往 C 盘人为目录（如 ``C:\\ark-data``）或 Git 仓库树；
3. 客户端运行期首次初始化本机生成特征，不随安装包分发游戏解包素材。
"""

from client.bootstrap.data_init import (
    DEFAULT_ENEMY_STAT_SCALES,
    DEFAULT_OP_STAT_SCALES,
    TARGET_PUBLIC_FILES,
    TILE_KEY_VOCAB,
    BootstrapConfig,
    BootstrapResult,
    default_client_data_dir,
    initialize_public_game_data,
    validate_data_dir,
)

__all__ = [
    "DEFAULT_ENEMY_STAT_SCALES",
    "DEFAULT_OP_STAT_SCALES",
    "TARGET_PUBLIC_FILES",
    "TILE_KEY_VOCAB",
    "BootstrapConfig",
    "BootstrapResult",
    "default_client_data_dir",
    "initialize_public_game_data",
    "validate_data_dir",
]
