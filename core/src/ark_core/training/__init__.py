"""训练管线：自监督预训练 → 行为克隆 → 增强 → DAgger 纠偏。

纪律：一切超参入 configs/（yaml），禁止代码内魔法数字；
每次实验登记 config 哈希 + 数据版本 + 结果。
"""

from pkgutil import extend_path
__path__ = extend_path(__path__, __name__)
