-- Read-only reproduction queries for GLM-5.2 M16 DeepEP analysis.
-- Bind :graph_id to the first query's graphId and :steps to 100.

-- 1. Canonical active Graph.
SELECT graphId,COUNT(DISTINCT graphNodeId) AS nodes,COUNT(*) AS calls
FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId IS NOT NULL
GROUP BY graphId ORDER BY calls DESC LIMIT 1;

-- 2. Exact replay reconstruction. Every row must have the canonical node count.
WITH ranked AS (
 SELECT deviceId,start,end,graphNodeId,
        ROW_NUMBER() OVER (
          PARTITION BY deviceId,graphNodeId ORDER BY start,end
        ) replay
 FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId=:graph_id
)
SELECT deviceId,replay,COUNT(*) AS nodes,MIN(start),MAX(end),SUM(end-start)
FROM ranked WHERE replay<=100
GROUP BY deviceId,replay ORDER BY deviceId,replay;

-- 3. DeepEP exact invocation rows and launch resource shape.
WITH ranked AS (
 SELECT k.deviceId,k.start,k.end,k.streamId,k.graphNodeId,k.shortName,
        k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
        k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory,
        ROW_NUMBER() OVER (
          PARTITION BY k.deviceId,k.graphNodeId ORDER BY k.start,k.end
        ) replay
 FROM CUPTI_ACTIVITY_KIND_KERNEL k WHERE k.graphId=:graph_id
)
SELECT r.deviceId,r.replay,s.value AS kernel,r.start,r.end,r.end-r.start AS duration_ns,
       r.streamId,r.graphNodeId,r.gridX,r.gridY,r.gridZ,r.blockX,r.blockY,r.blockZ,
       r.registersPerThread,r.staticSharedMemory,r.dynamicSharedMemory
FROM ranked r JOIN StringIds s ON s.id=r.shortName
WHERE r.replay<=100 AND s.value IN ('dispatch','combine')
ORDER BY r.deviceId,r.replay,r.start,r.end;

-- 4. B300 resource limits used for the static occupancy bound.
SELECT id,name,smCount,maxRegistersPerSm,maxShmemPerSm,maxWarpsPerSm,
       maxBlocksPerSm,maxThreadsPerBlock
FROM TARGET_INFO_GPU ORDER BY id;
