"""Mark the RUNNING trials of a tuning study as FAIL, e.g. after its workers got stuck or were killed.

A worker that dies leaves its trial RUNNING in the Optuna database forever. Run this (with no
workers of that study running) before resuming the study: run_tuning_kestrel.sh does it when
RESUME_TUNING=1.

The study is the one tuning.py resumes without --restart_tuning: the most recent
"tuning_<model>_<run_name>_<SLURM job id>" study in the run's database, or --study_name.

    python fail_stale_optuna_trials.py --model svr --model_config <config.yaml> [--study_name ...] [--dry_run]
"""
import argparse
import logging
import re

import yaml
from optuna.trial import TrialState

from wind_forecasting.utils.optuna_config_utils import generate_db_setup_params
from wind_forecasting.utils.optuna_storage import setup_optuna_storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--study_name", default=None, help="full study name (default: most recent)")
    parser.add_argument("--dry_run", action="store_true", help="only report what would change")
    args = parser.parse_args()

    with open(args.model_config) as fp:
        model_config = yaml.safe_load(fp)
    db_setup_params = generate_db_setup_params(args.model, model_config)
    # rank != 0: connect only, never create or reset anything
    storage, _ = setup_optuna_storage(db_setup_params=db_setup_params, restart_tuning=False, rank=1)

    prefix = db_setup_params["base_study_prefix"]
    if args.study_name:
        study_name = args.study_name
    else:
        pattern = re.compile(rf"{re.escape(prefix)}_(\d{{8}})")
        candidates = [(int(m.group(1)), s.study_name) for s in storage.get_all_studies()
                      if (m := pattern.fullmatch(s.study_name))]
        if not candidates:
            raise SystemExit(f"No study named {prefix}_<job id> found.")
        study_name = max(candidates)[1]

    study_id = storage.get_study_id_from_name(study_name)
    trials = storage.get_all_trials(study_id, deepcopy=False)
    counts = {state.name: sum(t.state == state for t in trials) for state in TrialState}
    logging.info(f"Study {study_name}: {counts}")

    running = [t for t in trials if t.state == TrialState.RUNNING]
    for t in running:
        if args.dry_run:
            logging.info(f"Would mark trial {t.number} (started {t.datetime_start}) FAIL")
        else:
            storage.set_trial_state_values(t._trial_id, state=TrialState.FAIL)
            logging.info(f"Marked trial {t.number} (started {t.datetime_start}) FAIL")
    logging.info(f"{'Would mark' if args.dry_run else 'Marked'} {len(running)} RUNNING trial(s) FAIL in {study_name}.")


if __name__ == "__main__":
    main()
