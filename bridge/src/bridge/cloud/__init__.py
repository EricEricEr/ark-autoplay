"""采集调度协议：账号练度、在途任务与可核验的临时数据交接。"""

PROTOCOL = "collector_cloud/1"
SERVER_VERSION = "0.4.2"
SYNC_SECONDS = 24 * 60 * 60
ASSIGNED_TTL_SECONDS = 2 * SYNC_SECONDS
RETENTION_SECONDS = 2 * 24 * 60 * 60
