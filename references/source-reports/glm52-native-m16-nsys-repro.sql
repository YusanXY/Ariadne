-- Reusable NSys SQLite checks for the GLM-5.2 M16 formal trace.
-- Replace :graph_id (2 here) and :steps (100 here) if needed.

-- 1. Raw Graph-node completeness and boundary partials.
WITH freq AS (
  SELECT deviceId, graphNodeId, COUNT(*) AS occurrences
  FROM CUPTI_ACTIVITY_KIND_KERNEL
  WHERE graphId = 2
  GROUP BY deviceId, graphNodeId
)
SELECT deviceId, SUM(occurrences) AS raw_nodes, COUNT(*) AS distinct_nodes,
       MIN(occurrences) AS min_occurrences, MAX(occurrences) AS max_occurrences
FROM freq GROUP BY deviceId ORDER BY deviceId;

-- 2. Strict replay reconstruction. Every returned row must have 3041 nodes.
WITH ranked AS (
  SELECT deviceId,start,end,graphNodeId,
         ROW_NUMBER() OVER (
           PARTITION BY deviceId,graphNodeId ORDER BY start,end
         ) AS replay
  FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId=2
)
SELECT deviceId,replay,MIN(start) AS replay_start,MAX(end) AS replay_end,
       COUNT(*) AS nodes,SUM(end-start) AS sum_kernel_ns
FROM ranked WHERE replay<=100
GROUP BY deviceId,replay ORDER BY deviceId,replay;

-- 3. Strict per-device horizon bounds.
WITH ranked AS (
  SELECT deviceId,start,end,graphNodeId,
         ROW_NUMBER() OVER (
           PARTITION BY deviceId,graphNodeId ORDER BY start,end
         ) AS replay
  FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId=2
)
SELECT deviceId,MIN(start) AS lo,MAX(end) AS hi,COUNT(*) AS graph_nodes
FROM ranked WHERE replay<=100 GROUP BY deviceId ORDER BY deviceId;

-- 4. Host cudaGraphLaunch counts by scheduler process/thread.
SELECT r.globalTid,COUNT(*) AS launches,MIN(r.start),MAX(r.end),SUM(r.end-r.start)
FROM CUPTI_ACTIVITY_KIND_RUNTIME r
JOIN StringIds s ON s.id=r.nameId
WHERE s.value='cudaGraphLaunch_v10000'
GROUP BY r.globalTid ORDER BY MIN(r.start);

-- 5. Dynamic metadata AllGather evidence inside the exact strict horizons.
WITH ranked AS (
  SELECT deviceId,start,end,graphNodeId,
         ROW_NUMBER() OVER (
           PARTITION BY deviceId,graphNodeId ORDER BY start,end
         ) AS replay
  FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId=2
), span AS (
  SELECT deviceId,MIN(start) AS lo,MAX(end) AS hi
  FROM ranked WHERE replay<=100 GROUP BY deviceId
)
SELECT k.deviceId,COUNT(*) AS calls,SUM(k.end-k.start) AS duration_ns
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN span p ON p.deviceId=k.deviceId
JOIN StringIds s ON s.id=k.demangledName
WHERE k.graphId IS NULL AND k.start>=p.lo AND k.end<=p.hi
  AND s.value LIKE '%ncclDevKernel_AllGather%'
GROUP BY k.deviceId ORDER BY k.deviceId;

-- 6. D2H sizes in strict spans. Expected per rank over 99 gaps:
-- 128 B x 297; 8 B x 297; 64 B x 99; 4 B x 99.
WITH ranked AS (
  SELECT deviceId,start,end,graphNodeId,
         ROW_NUMBER() OVER (
           PARTITION BY deviceId,graphNodeId ORDER BY start,end
         ) AS replay
  FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId=2
), span AS (
  SELECT deviceId,MIN(start) AS lo,MAX(end) AS hi
  FROM ranked WHERE replay<=100 GROUP BY deviceId
)
SELECT m.deviceId,m.bytes,COUNT(*) AS calls,SUM(m.end-m.start) AS duration_ns
FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN span p ON p.deviceId=m.deviceId
WHERE m.copyKind=2 AND m.start>=p.lo AND m.end<=p.hi
GROUP BY m.deviceId,m.bytes ORDER BY m.deviceId,m.bytes;

-- 7. Exact top Graph kernels, excluding boundary partials.
WITH ranked AS (
  SELECT deviceId,start,end,graphNodeId,
         ROW_NUMBER() OVER (
           PARTITION BY deviceId,graphNodeId ORDER BY start,end
         ) AS replay
  FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId=2
), span AS (
  SELECT deviceId,MIN(start) AS lo,MAX(end) AS hi
  FROM ranked WHERE replay<=100 GROUP BY deviceId
)
SELECT short.value AS short_name,demangled.value AS demangled_name,
       COUNT(*) AS calls,SUM(k.end-k.start) AS sum_kernel_ns
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN span p ON p.deviceId=k.deviceId
JOIN StringIds short ON short.id=k.shortName
JOIN StringIds demangled ON demangled.id=k.demangledName
WHERE k.graphId=2 AND k.start>=p.lo AND k.end<=p.hi
GROUP BY short.value,demangled.value
ORDER BY sum_kernel_ns DESC;

-- 8. Kernel active-union proxy for the strict enclosing horizons.
WITH ranked AS (
  SELECT deviceId,start,end,graphNodeId,
         ROW_NUMBER() OVER (
           PARTITION BY deviceId,graphNodeId ORDER BY start,end
         ) AS replay
  FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId=2
), span AS (
  SELECT deviceId,MIN(start) AS lo,MAX(end) AS hi
  FROM ranked WHERE replay<=100 GROUP BY deviceId
), intervals AS (
  SELECT k.deviceId,k.start,k.end
  FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN span p ON p.deviceId=k.deviceId
  WHERE k.start>=p.lo AND k.end<=p.hi
), with_previous_max AS (
  SELECT *,MAX(end) OVER (
    PARTITION BY deviceId ORDER BY start,end
    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
  ) AS previous_max_end
  FROM intervals
), marked AS (
  SELECT *,CASE WHEN previous_max_end IS NULL OR start>previous_max_end
                THEN 1 ELSE 0 END AS new_island
  FROM with_previous_max
), islanded AS (
  SELECT *,SUM(new_island) OVER (
    PARTITION BY deviceId ORDER BY start,end
  ) AS island
  FROM marked
), merged AS (
  SELECT deviceId,island,MIN(start) AS start,MAX(end) AS end
  FROM islanded GROUP BY deviceId,island
)
SELECT deviceId,SUM(end-start) AS active_union_ns,
       SUM(end-start)/100.0 AS active_union_ns_per_replay
FROM merged GROUP BY deviceId ORDER BY deviceId;
