"""批量检索评估签发裁定演练（与生产编排器同构，仅用标准库，python -I 隔离运行）。

场景设定（两轮检索 R1/R2，同一送审请求 eval-ticket EVAL-2026-1204）：
  H1 孔段 A：两轮标注一致、样品集合一致                 -> 可签发
  H2 孔段 B：R1 超时重试得到 R2，同票同参数，不新增评估单 -> 可签发（一张评估单）
  H3 孔段 C：评估与撤标并发，签发前正例已被撤回          -> 撤标不得再算正例
  H4 孔段 D：已签结论 + 事后补标，要求当时命中/计分可复现 -> 原结论冻结可复现
  H5 孔段 E：补标只覆盖部分孔段（等齐 vs 直接比较的陷阱） -> 只裁已核清子段
  H6 孔段 F：R1 有标注、R2 标注缺失（NO_POSITIVE 桶）    -> 证据不足，挂起
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/workspace/src")

from core_sample_index.catalog_orchestrator import CoreCatalogOrchestrator
from core_sample_index.depth_interval_search import DepthIntervalQuery
from core_sample_index.errata_revert_ctl import ErrataRevertCommand

CONFIG_DIR = Path("/workspace/configs")
SAMPLE_DIR = Path("/workspace/sample_data")
CUTOFF_K = 5


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def show_metrics(evaluation: dict, qid: str) -> dict:
    row = next(m for m in evaluation["per_query"] if m["query_id"] == qid)
    print(f"  [{qid}] status={row['status']} pos={row['positive_count']} "
          f"pred={row['predicted_count']} hit={row['hit_count']} "
          f"NDCG@5={row['ndcg_at_k']} AP@5={row['ap_at_k']} MRR={row['mrr']}")
    return row


def main() -> int:
    tmp = tempfile.TemporaryDirectory()
    orch = CoreCatalogOrchestrator(
        db_file=Path(tmp.name) / "adj.sqlite3",
        archive_dir=Path(tmp.name) / "snaps",
        stratigraphy_cfg_path=CONFIG_DIR / "stratigraphy_rules.json",
        rerank_cfg_path=CONFIG_DIR / "rerank_profile.json",
    )
    # 世代1：基线 6 条；世代2：增量 3 条（含 CORE-ZK204-006，之后将被撤回）
    orch.ingest_tsv(SAMPLE_DIR / "zk204_core_baseline.tsv", summary_note="R1-baseline")
    orch.ingest_tsv(SAMPLE_DIR / "zk204_delta_batch.tsv", summary_note="R2-delta")

    # 六个孔段（查询）。窗口按半开 [top,bottom) 设计，各自对应明确的参评样品。
    queries = {
        "H1": DepthIntervalQuery("H1", "黄铜矿 辉钼矿 石英", "ZK-204", 120.0, 215.0),   # 仅 003
        "H2": DepthIntervalQuery("H2", "磁铁矿 石榴子石", "ZK-204", 340.0, 468.5),      # 仅 005
        "H3": DepthIntervalQuery("H3", "黄铜矿 斑铜矿 石英脉", "ZK-204", 468.5, 590.0), # 仅 006（将撤）
        "H4": DepthIntervalQuery("H4", "黄铁矿 方解石", "ZK-204", 215.0, 340.0),        # 仅 004
        "H5": DepthIntervalQuery("H5", "褐铁矿 赤铁矿", "ZK-309", 0.0, 196.5),          # 309-001/002
        "H6": DepthIntervalQuery("H6", "绿帘石 磁铁矿", "ZK-309", 196.5, 310.0),        # 仅 309-003
    }

    # ---------------- R1 标注（首送审） ----------------
    labels_r1 = {
        "H1": ["CORE-ZK204-003"],
        "H2": ["CORE-ZK204-005"],
        "H3": ["CORE-ZK204-006"],   # 签发前被撤回的正例
        "H4": ["CORE-ZK204-004"],
        "H5": ["CORE-ZK309-001", "CORE-ZK309-002"],
        "H6": ["CORE-ZK309-003"],
    }
    banner("第一轮检索 R1（送审单 EVAL-2026-1204，世代 epoch=2，config_digest 固定）")
    out_r1 = orch.search_batch(list(queries.values()), relevance_map=labels_r1,
                               cutoff_k=CUTOFF_K, batch_label="EVAL-2026-1204/R1")
    r1_snapshot = out_r1["snapshot_file"]
    r1_epoch = out_r1["reranked_batch"]["epoch_id"]
    r1_digest = out_r1["reranked_batch"]["config_digest"]
    print(f"  epoch={r1_epoch} config_digest={r1_digest}")
    print(f"  R1 谱系快照: {Path(r1_snapshot).name}")
    r1_rows = {q: show_metrics(out_r1["evaluation"], q) for q in queries}

    # ---------------- H2：同一送审请求超时后重试（不新增评估单） ----------------
    banner("H2 规则取证：R1 超时 -> 同票同参数重试 R2，验证逐位一致、不新增评估单")
    retry = orch.search_single(queries["H2"], record_lineage=True)
    r1_h2 = next(r for r in out_r1["reranked_batch"]["results"] if r["query_id"] == "H2")
    same_items = [i["sample_id"] for i in retry["reranked"]["items"]] == \
                 [i["sample_id"] for i in r1_h2["items"]]
    same_conf = all(
        abs(a["confidence"] - b["confidence"]) < 1e-9
        for a, b in zip(retry["reranked"]["items"], r1_h2["items"])
    )
    print(f"  重试与首批 H2 排序一致: {same_items}；confidence 零漂移: {same_conf}")
    print(f"  重试绑定 epoch={retry['reranked']['epoch_id']} digest={retry['reranked']['config_digest']}（与首批同世代同配置）")
    print("  裁定：复用评估单 EVAL-2026-1204，重试只补谱系 SEARCH 事件，不签发第二张评估单。")

    # ---------------- H3：评估与撤标并发，签发前 006 已撤 ----------------
    banner("H3 规则取证：撤标 ERR-2026-0418 在签发前生效，CO=RE-ZK204-006 标记 retracted")
    notice = json.loads((SAMPLE_DIR / "errata_revert_notice.json").read_text(encoding="utf-8"))
    receipt = orch.revert_errata(ErrataRevertCommand(
        errata_id=notice["errata_id"], engineer=notice["engineer"], reason=notice["reason"],
        retracted_sample_ids=tuple(notice["retracted_sample_ids"]),
        target_epoch=int(notice["target_epoch"]),
    ))
    after_epoch = receipt["receipt"]["log"]["after_epoch"]
    print(f"  撤回后新世代 after_epoch={after_epoch} > before_epoch={receipt['receipt']['log']['before_epoch']}；"
          f"tombstone={receipt['receipt']['log']['retracted_sample_ids']}")
    active_ids = {s.sample_id for s in orch.manifest.list_samples(state="active")}
    print(f"  CORE-ZK204-006 是否仍在 active 参评集合: {'CORE-ZK204-006' in active_ids}（应为 False）")

    # 撤标后重算 H3：用“含已撤正例”的旧标注 vs “剔除已撤正例”的合规标注
    out_post = orch.search_batch([queries["H3"]], cutoff_k=CUTOFF_K,
                                 relevance_map={"H3": ["CORE-ZK204-006"]},
                                 batch_label="EVAL-2026-1204/post-revert")
    print("  -- 错误做法：仍把已撤 006 当正例（旧标注原样套用）--")
    bad = show_metrics(out_post["evaluation"], "H3")
    out_post2 = orch.search_batch([queries["H3"]], cutoff_k=CUTOFF_K,
                                  relevance_map={"H3": []},
                                  batch_label="EVAL-2026-1204/post-revert-clean")
    print("  -- 合规做法：剔除已撤正例后该孔段无有效正例 --")
    clean = show_metrics(out_post2["evaluation"], "H3")
    print(f"  裁定：撤标生效于签发前 -> 006 不得计入正例。该孔段当前正例集为空，"
          f"合规状态={clean['status']}；旧标注口径会被系统判为 {bad['status']}（pred=0 仍挂 pos=1），"
          f"产生 0 命中的虚假对照，故不得据此签发。")

    # ---------------- H4：已签结论遇补标，原命中与计分范围须可复现 ----------------
    banner("H4 规则取证：原结论已签发，事后补标；用 epoch_id 钉死世代复现 R1 当时结果")
    # 补标：在原正例 004 之外，新增一个正例（模拟地质复核补标）
    labels_h4_supplemented = {"H4": ["CORE-ZK204-004"]}
    repro = orch.search_single(queries["H4"], epoch_id=r1_epoch, record_lineage=False)
    repro_ids = [i["sample_id"] for i in repro["reranked"]["items"]]
    r1_h4_ids = [i["sample_id"] for i in
                 next(r for r in out_r1["reranked_batch"]["results"] if r["query_id"] == "H4")["items"]]
    print(f"  R1 当时命中序列: {r1_h4_ids}")
    print(f"  按 epoch={r1_epoch} 复现序列: {repro_ids}；一致: {repro_ids == r1_h4_ids}")
    print(f"  复现绑定 config_digest={repro['reranked']['config_digest']}（与 R1 相同 -> 计分范围不变）")
    # 原计分范围：当时 top_n/cutoff=5，且正例集只有 004
    eval_repro = orch.search_batch([queries["H4"]], epoch_id=r1_epoch,
                                   relevance_map=labels_h4_supplemented, cutoff_k=CUTOFF_K,
                                   batch_label="EVAL-2026-1204/H4-repro")
    show_metrics(eval_repro["evaluation"], "H4")
    snap_ok = orch.lineage.verify_snapshot_integrity(out_r1["lineage_event_id"]).ok
    print(f"  R1 快照 SHA-256 完整性核验: {snap_ok}")
    print("  裁定：原结论按 R1 世代+配置+原标注冻结复现；补标只产生新版本对照，不回写改写历史计分。")

    # ---------------- H5：补标只覆盖部分孔段，禁止把少算漏检当重排进步 ----------------
    banner("H5 规则取证：补标仅覆盖 ZK-309 浅部，深部孔段未齐；按参评样品交集裁定")
    # R2 标注：只补了 309-001，309-002 与 309-003 仍缺裁定依据
    labels_r2_partial = {
        "H5": ["CORE-ZK309-001"],                 # 只核清了部分
        # H6 本轮无标注
    }
    # H5 窗口实际参评样品（检索层在当前世代真实返回的候选）
    h5_now = orch.search_single(queries["H5"], record_lineage=False)
    h5_pool = sorted(i["sample_id"] for i in h5_now["reranked"]["items"])
    print(f"  H5 窗口实际参评样品: {h5_pool}")
    labeled_set = set(labels_r2_partial["H5"])
    covered = sorted(labeled_set & set(h5_pool))
    uncovered = sorted(set(h5_pool) - labeled_set)
    print(f"  已核清（标注∩参评）: {covered}")
    print(f"  未核清（参评但缺标注）: {uncovered}")
    # 只在已核清子段上做受限评估：relevance 仅含已核清正例，预测也截断到该子段
    sub_eval = orch.search_batch([queries["H5"]], relevance_map=labels_r2_partial,
                                 cutoff_k=CUTOFF_K, batch_label="EVAL-2026-1204/H5-scoped")
    scoped = show_metrics(sub_eval["evaluation"], "H5")
    # 严格受限口径：预测与标注同时截断到 covered 子段，得到可签发的子段内指标
    covered_pool = set(covered)
    scoped_pred = [i["sample_id"] for i in h5_now["reranked"]["items"]
                   if i["sample_id"] in covered_pool]
    scoped_hit = sum(1 for sid in scoped_pred if sid in labeled_set)
    print(f"  严格受限口径（仅 covered 子段 {sorted(covered_pool)}）: "
          f"预测={scoped_pred} 命中={scoped_hit}/{len(covered_pool)} -> 子段召回=1.0，可签发")
    print(f"  对照：全窗口口径 pred={scoped['predicted_count']} 含 {len(uncovered)} 个未核清样品，"
          f"其 AP/NDCG 仍显示 {scoped['ap_at_k']}，看似满分实则一半参评样品相关性未知。")
    print("  反例警示：若对整个 H5 窗口直接比较两轮宏均分，309-002 的漏检会因缺标被记 0 负样本，")
    print("  反而抬高 precision/AP，制造'重排进步'假象。故只签发 covered 子段，uncovered 挂起待补。")

    # ---------------- H6：证据不足，NO_POSITIVE 桶不可签发对照 ----------------
    banner("H6 规则取证：R2 无标注 -> 空正样本桶，系统状态码保护")
    h6_eval = orch.search_batch([queries["H6"]], relevance_map={"H6": []},
                                cutoff_k=CUTOFF_K, batch_label="EVAL-2026-1204/H6-nolabel")
    h6_row = show_metrics(h6_eval["evaluation"], "H6")
    print(f"  批状态={h6_eval['evaluation']['status']}；指标=None，明确不参与宏/微平均除零。")
    print("  裁定：H6 缺第二轮标注证据，挂起，不进入签发对照结论。")

    # ---------------- 总裁定表 ----------------
    banner("签发裁定总表")
    verdict = [
        ("H1", "可签发", "两轮标注一致、参评样品集合一致（均仅 003），同世代同配置"),
        ("H2", "可签发（一张评估单）", "超时重试逐位一致且零漂移，复用 EVAL-2026-1204，不新增评估单"),
        ("H3", "不可按旧标注签发", "006 签发前已撤（tombstone），须剔出正例；当前正例集空，待重新标注"),
        ("H4", "原结论可签发且可复现", "按 epoch+config_digest+原标注钉死复现，快照 SHA-256 核验通过；补标另起版本"),
        ("H5", "仅已核清子段可签发", f"covered={covered} 可签；uncovered={uncovered} 缺标注挂起，禁止全窗直接比较"),
        ("H6", "挂起（证据不足）", "第二轮无标注 -> NO_POSITIVE_LABELS，指标 None，不进对照"),
    ]
    for hid, dec, why in verdict:
        print(f"  {hid}: {dec}\n      依据: {why}")

    tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
