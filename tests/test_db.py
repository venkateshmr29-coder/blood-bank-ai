import tempfile
import unittest
from pathlib import Path

from blood_bank_ai.db import (
    clear_redistribution_decisions,
    get_audit_events,
    get_redistribution_decisions,
    get_simulation_runs,
    init_db,
    log_audit_event,
    save_redistribution_decision,
    save_simulation_run,
)


class DatabasePersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_bloodgrid.db"
        init_db(self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_redistribution_decision_lifecycle(self):
        save_redistribution_decision(
            transfer_key="abc123",
            transfer_id="RDB-001",
            source_hospital="National Blood Centre",
            destination_hospital="Rural Hospital",
            blood_group="O-",
            component="PRBC",
            units=8,
            priority="🔴 Critical Priority",
            status="Approved",
            reason="Critical O- shortage",
            notes="Verified by senior officer",
            db_path=self.db_path,
        )
        df = get_redistribution_decisions(db_path=self.db_path)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["status"], "Approved")
        self.assertEqual(df.iloc[0]["units"], 8)

        # Upsert decision to Rejected
        save_redistribution_decision(
            transfer_key="abc123",
            transfer_id="RDB-001",
            source_hospital="National Blood Centre",
            destination_hospital="Rural Hospital",
            blood_group="O-",
            component="PRBC",
            units=8,
            priority="🔴 Critical Priority",
            status="Rejected",
            reason="Critical O- shortage",
            notes="Route blocked",
            db_path=self.db_path,
        )
        df2 = get_redistribution_decisions(db_path=self.db_path)
        self.assertEqual(len(df2), 1)
        self.assertEqual(df2.iloc[0]["status"], "Rejected")

        clear_redistribution_decisions(db_path=self.db_path)
        df3 = get_redistribution_decisions(db_path=self.db_path)
        self.assertTrue(df3.empty)

    def test_simulation_runs_and_audit_log(self):
        save_simulation_run(
            scenario_name="Sudden Accident / Trauma Surge",
            params={"demand_increase_pct": 120, "duration_days": 10},
            results_summary={"Baseline": {"fulfilment_pct": 72.5}},
            db_path=self.db_path,
        )
        runs = get_simulation_runs(limit=5, db_path=self.db_path)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["scenario_name"], "Sudden Accident / Trauma Surge")

        log_audit_event("TestModule", "UnitCheck", "All good", db_path=self.db_path)
        events = get_audit_events(limit=10, db_path=self.db_path)
        self.assertGreaterEqual(len(events), 2)


if __name__ == "__main__":
    unittest.main()
