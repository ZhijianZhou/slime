import importlib.util
import json
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "claudecode-ags"
    / "code_repeated_sampling_analysis.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("code_repeated_sampling_analysis", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def row(task, idx, resolved, **kwargs):
    base = {
        "task_id": task,
        "instance_id": task,
        "repo": task.split("__")[0],
        "session_id": f"run{idx}:{task}",
        "run_id": f"run{idx}",
        "resolved": resolved,
        "total_steps": 20 + idx,
        "final_step": 20 + idx,
        "first_gold_edit_step": 5 + idx,
        "localize_to_gold_edit_delay": 4 + idx,
        "post_localization_detour_steps": 4 + idx,
        "post_localization_target_focus_ratio": 0.8 if resolved else 0.2,
        "post_gold_edit_thrash_signal_count": 0 if resolved else 3,
        "post_targeted_validation_thrash_count": 0 if resolved else 2,
        "edit_thrash_count": 0 if resolved else 3,
        "non_gold_edit_count": 0 if resolved else 2,
        "targeted_validation_after_gold_edit": resolved,
        "targeted_validation_event_count_after_gold_edit": 1 if resolved else 0,
        "has_validation_improvement": resolved,
        "has_validation_regression": False if resolved else True,
        "submitted_after_passing_validation": resolved,
        "submitted_after_failing_validation": False if resolved else True,
        "gold_hunk_overlap_any": resolved,
        "agent_edit_near_gold_hunk": resolved,
        "gold_function_overlap_any": resolved,
        "gold_hunk_overlap_ratio": 1.0 if resolved else 0.0,
        "min_distance_to_gold_hunk": 0 if resolved else 50,
        "diff_text_similarity_to_gold": 0.9 if resolved else 0.1,
        "patch_size_ratio_agent_to_gold": 1.0 if resolved else 4.0,
        "reran_targeted_validation_after_feedback_edit": resolved,
        "primary_failure_tag": "resolved" if resolved else "edit_thrash",
        "failure_tags": [] if resolved else ["edit_thrash"],
    }
    base.update(kwargs)
    return base


class RepeatedSamplingAnalysisTest(unittest.TestCase):
    def test_task_summary_buckets_and_entropy(self):
        mod = load_module()
        rows = [
            row("repo__all_success", 1, True),
            row("repo__all_success", 2, True),
            row("repo__all_success", 3, True),
            row("repo__mixed", 1, True),
            row("repo__mixed", 2, False, primary_failure_tag="edit_thrash"),
            row("repo__mixed", 3, False, primary_failure_tag="weak_validation"),
            row("repo__all_failed", 1, False, primary_failure_tag="no_gold_localization"),
            row("repo__all_failed", 2, False, primary_failure_tag="no_gold_localization"),
            row("repo__all_failed", 3, False, primary_failure_tag="no_gold_localization"),
        ]
        tasks, aggregate = mod.build_task_level_summary(rows, expected_runs_per_task=3, min_runs_per_task=2)

        by_task = {task["task_id"]: task for task in tasks}
        self.assertEqual(by_task["repo__all_success"]["difficulty_bucket"], "all_success")
        self.assertEqual(by_task["repo__mixed"]["difficulty_bucket"], "hard")
        self.assertEqual(by_task["repo__all_failed"]["difficulty_bucket"], "all_failed")
        self.assertIs(by_task["repo__mixed"]["has_success_and_failure"], True)
        self.assertEqual(by_task["repo__all_failed"]["dominant_failure_tag"], "no_gold_localization")
        self.assertGreater(by_task["repo__mixed"]["failure_tag_entropy"], 0)
        self.assertEqual(aggregate["num_tasks"], 3)
        self.assertEqual(aggregate["difficulty_bucket_counts"]["hard"], 1)
        self.assertEqual(aggregate["mixed_outcome_tasks"], 1)

    def test_within_task_delta_prefers_success_direction(self):
        mod = load_module()
        rows = [
            row("repo__mixed", 1, True, post_localization_detour_steps=2, diff_text_similarity_to_gold=0.8),
            row("repo__mixed", 2, False, post_localization_detour_steps=12, diff_text_similarity_to_gold=0.2),
            row("repo__mixed", 3, False, post_localization_detour_steps=18, diff_text_similarity_to_gold=0.1),
        ]
        tasks, _ = mod.build_task_level_summary(rows, expected_runs_per_task=3, min_runs_per_task=2)
        result, per_task = mod.compute_within_task_deltas(rows, tasks)

        by_signal = {item["signal"]: item for item in result["signals"]}
        self.assertEqual(by_signal["post_localization_detour_steps"]["success_better_rate"], 1.0)
        self.assertGreater(by_signal["post_localization_detour_steps"]["median_success_better_delta"], 0)
        self.assertEqual(by_signal["diff_text_similarity_to_gold"]["success_better_rate"], 1.0)
        self.assertGreaterEqual(len(per_task), 1)

    def test_preference_pairs_and_reranking_outputs(self):
        mod = load_module()
        rows = [
            row("repo__mixed", 1, True, diff_text_similarity_to_gold=0.9, post_localization_detour_steps=2),
            row("repo__mixed", 2, False, diff_text_similarity_to_gold=0.2, post_localization_detour_steps=20),
            row("repo__mixed", 3, False, diff_text_similarity_to_gold=0.1, post_localization_detour_steps=30),
            row("repo__all_failed", 1, False),
            row("repo__all_failed", 2, False),
            row("repo__all_success", 1, True),
            row("repo__all_success", 2, True),
        ]
        tasks, _ = mod.build_task_level_summary(rows, expected_runs_per_task=3, min_runs_per_task=2)
        pairs, pair_summary = mod.build_preference_pairs(rows, tasks)
        reranking = mod.run_reranking(rows, tasks, random_trials=50, seed=0)

        self.assertTrue(any(pair["preference_type"] == "success_over_failure" for pair in pairs))
        self.assertGreaterEqual(pair_summary["confidence_counts"]["high"], 1)
        self.assertGreater(reranking["policies"]["oracle_best_of_9"]["selected_resolved_rate"], 0)
        self.assertGreaterEqual(
            reranking["policies"]["highest_diff_similarity"]["selected_resolved_rate"],
            reranking["policies"]["random_pick"]["selected_resolved_rate_mean"] - 0.2,
        )

    def test_end_to_end_writes_expected_files(self):
        import tempfile

        mod = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            signals = tmp_path / "signals.jsonl"
            records = [
                row("repo__mixed", 1, True),
                row("repo__mixed", 2, False),
                row("repo__all_failed", 1, False),
                row("repo__all_failed", 2, False),
            ]
            signals.write_text("\n".join(json.dumps(record) for record in records) + "\n")
            out = tmp_path / "out"

            summary = mod.run_analysis(
                signals_jsonl=signals,
                output_dir=out,
                min_runs_per_task=2,
                expected_runs_per_task=2,
                random_trials=20,
                seed=0,
            )

            expected = [
                "task_level_summary.jsonl",
                "task_level_summary.csv",
                "task_level_aggregate.json",
                "within_task_paired_deltas.json",
                "within_task_paired_deltas.csv",
                "task_difficulty_summary.json",
                "task_difficulty_summary.csv",
                "preference_pairs.jsonl",
                "preference_pairs_summary.json",
                "reranking_policy_results.json",
                "reranking_selected_sessions.csv",
                "failure_mode_consistency.json",
                "failure_mode_consistency.csv",
                "index.html",
            ]
            for name in expected:
                self.assertTrue((out / name).exists(), name)
            self.assertTrue((out / "34_within_task_signal_deltas.svg").exists())
            self.assertEqual(summary["task_level"]["num_tasks"], 2)


if __name__ == "__main__":
    unittest.main()
