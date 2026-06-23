import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "claudecode-ags"
    / "code_commitment_analysis.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("code_commitment_analysis", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sample(task, idx, resolved, **kwargs):
    base = {
        "task_id": task,
        "instance_id": task,
        "repo": task.split("__")[0],
        "session_id": f"run{idx}:{task}",
        "run_id": f"run{idx}",
        "resolved": resolved,
        "total_steps": 50,
        "final_step": 49,
        "submit_step": 45,
        "localized_any_gold_file": True,
        "edited_any_gold_file": True,
        "targeted_validation_after_gold_edit": True,
        "validation_after_gold_edit": True,
        "agent_edit_near_gold_hunk": resolved,
        "gold_hunk_overlap_any": resolved,
        "post_localization_target_focus_ratio": 0.8 if resolved else 0.2,
        "submitted_after_passing_validation": resolved,
        "has_validation_improvement": resolved,
        "post_localization_detour_steps": 3 if resolved else 25,
        "post_gold_edit_thrash_signal_count": 0 if resolved else 4,
        "post_targeted_validation_thrash_count": 0 if resolved else 3,
        "non_gold_edit_count": 0 if resolved else 3,
        "patch_size_ratio_agent_to_gold": 1.0 if resolved else 4.0,
        "submitted_after_failing_validation": False if resolved else True,
        "first_gold_localization_step": 2,
        "first_gold_edit_step": 6 if resolved else 30,
        "first_targeted_validation_after_gold_edit_step": 9 if resolved else 34,
        "first_validation_after_gold_edit_step": 9 if resolved else 34,
        "localize_to_gold_edit_delay": 4 if resolved else 28,
        "gold_edit_to_end_delay": 39 if resolved else 19,
        "targeted_validation_event_count_after_gold_edit": 2 if resolved else 1,
        "diff_text_similarity_to_gold": 0.9 if resolved else 0.1,
        "primary_failure_tag": "resolved" if resolved else "weak_validation",
    }
    base.update(kwargs)
    return base


class CommitmentAnalysisTest(unittest.TestCase):
    def test_tci_process_score_excludes_diff_similarity(self):
        mod = load_module()
        good_process_bad_diff = sample("repo__t1", 1, True, diff_text_similarity_to_gold=0.0)
        bad_process_good_diff = sample(
            "repo__t1",
            2,
            False,
            diff_text_similarity_to_gold=1.0,
            localized_any_gold_file=True,
            edited_any_gold_file=True,
            targeted_validation_after_gold_edit=False,
            post_localization_target_focus_ratio=0.0,
            post_localization_detour_steps=40,
            post_gold_edit_thrash_signal_count=6,
            post_targeted_validation_thrash_count=5,
            non_gold_edit_count=5,
        )
        rows = mod.add_commitment_scores([good_process_bad_diff, bad_process_good_diff])

        self.assertGreater(rows[0]["tci_process_only"], rows[1]["tci_process_only"])
        self.assertNotIn("diff_text_similarity_to_gold", rows[0]["tci_components"]["tci_process_only"])

    def test_commitment_state_and_divergence(self):
        mod = load_module()
        rows = mod.add_commitment_scores(
            [
                sample("repo__mixed", 1, True),
                sample("repo__mixed", 2, False, agent_edit_near_gold_hunk=False, gold_hunk_overlap_any=False),
            ]
        )
        state_rows, _ = mod.build_commitment_states(rows)
        divergence_rows, aggregate = mod.build_same_task_divergence(state_rows, expected_runs_per_task=2)

        by_session = {row["session_id"]: row for row in state_rows}
        self.assertEqual(by_session["run1:repo__mixed"]["final_commitment_state"], "commitment_confirmed")
        self.assertIn(by_session["run2:repo__mixed"]["final_commitment_state"], {"file_committed", "validated_commitment"})
        self.assertEqual(divergence_rows[0]["dominant_divergence_type"], "success_committed_failed_never_committed")
        self.assertEqual(aggregate["mixed_task_count"], 1)

    def test_process_reward_sanity_detects_stronger_reward(self):
        mod = load_module()
        rows = mod.add_commitment_scores(
            [
                sample("repo__mixed", 1, True),
                sample("repo__mixed", 2, False),
                sample("repo__mixed", 3, False, targeted_validation_after_gold_edit=False),
            ]
        )
        state_rows, _ = mod.build_commitment_states(rows)
        reward_summary, reward_pairs = mod.build_process_reward_sanity(state_rows)

        self.assertGreater(
            reward_summary["rewards"]["combined_commitment_reward"]["within_task_preference_accuracy"],
            0.5,
        )
        self.assertGreaterEqual(len(reward_pairs), 1)

    def test_end_to_end_writes_expected_outputs(self):
        mod = load_module()
        records = [
            sample("repo__mixed", 1, True),
            sample("repo__mixed", 2, False),
            sample("repo__all_success", 1, True),
            sample("repo__all_success", 2, True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            signals = tmp_path / "signals.jsonl"
            signals.write_text("\n".join(json.dumps(record) for record in records) + "\n")
            out = tmp_path / "out"
            summary = mod.run_analysis(
                signals_jsonl=signals,
                output_dir=out,
                expected_runs_per_task=2,
            )

            for name in [
                "session_commitment_scores.jsonl",
                "session_commitment_scores.csv",
                "tci_aggregate.json",
                "commitment_state_sessions.jsonl",
                "commitment_state_summary.json",
                "same_task_divergence_summary.jsonl",
                "same_task_divergence_summary.csv",
                "same_task_divergence_aggregate.json",
                "process_reward_sanity.json",
                "process_reward_pairwise.csv",
                "tci_reranking_results.json",
                "false_positive_negative_cases.json",
                "index.html",
            ]:
                self.assertTrue((out / name).exists(), name)
            self.assertTrue((out / "52_tci_bucket_vs_success.svg").exists())
            self.assertEqual(summary["sessions"], 4)


if __name__ == "__main__":
    unittest.main()
