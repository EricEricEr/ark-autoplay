"""ark_core.runtime：开发期闭环（bridge）与成品客户端（client）共用的轻量运行期组件。

本包只放两边都要用、且必须保持同一实现的模块，避免两套闭环各写一份后逐渐漂移：
- ``adaptive_decision``：自适应稀疏决策门控与双时间尺度里程碑追踪器；
- ``zero_maa``：进程级零 ``MaaCore.dll`` 自检；
- ``battle_ledger``：跨拍在场干员台账与幽灵部署回滚核验；
- ``post_battle``：纯视觉战后画面 7 态分类与过关横幅检测。

铁律：本包零 ``torch`` / ``cv2`` / ``pyarrow`` / ``bridge`` 依赖；``numpy`` 仅作可选加速。
子模块按需显式导入，本文件不做聚合导入，保持导入开销最小。
"""
