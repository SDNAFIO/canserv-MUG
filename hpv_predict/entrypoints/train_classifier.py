import pytorch_lightning as pl
import hydra
import patho_ml_lib.util.comet_logger as comet_logger

from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate

from hpv_predict.data import HPVDataModule
from hpv_predict.models import HPVClassifier


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    pl.seed_everything(cfg.seed, workers=True)

    trainer = instantiate(
        cfg.trainer,
        default_root_dir=HydraConfig.get().runtime.output_dir,
    )

    if trainer.global_rank == 0:
        comet_cfg = cfg.get("comet", {})
        comet_disabled = comet_cfg.get("disabled", False)
        api_key = comet_cfg.get("api_key", "")
        
        if not comet_disabled and api_key:
            comet_args = {
                'workspace': comet_cfg.get("workspace", ""),
                'project_name': comet_cfg.get("project_name", "hpv_predict"),
                'api_key': api_key,
            }
            comet_logger.init_logger(comet_args=comet_args, is_debugging=False, change_cwd=False)
            comet_logger.log_hyperparams(cfg)
            if comet_cfg.get("tags"):
                comet_logger.experiment.add_tags(comet_cfg.get("tags"))

    # Propagate world size and rank to the datamodule for dataset sharding
    # Prefer true distributed world size if available
    world_size = getattr(trainer, "world_size", None)
    if world_size is None:
        strategy = getattr(trainer, "strategy", None)
        world_size = getattr(strategy, "world_size", getattr(trainer, "num_devices", 1))
    try:
        rank = int(trainer.global_rank)
    except Exception:
        rank = 0

    datamodule = HPVDataModule(cfg, world_size=world_size, rank=rank)
    datamodule.setup()

    model = HPVClassifier(cfg, is_regression=datamodule.is_regression, label_names=datamodule.label_names)

    trainer.fit(model, datamodule=datamodule)


if __name__ == "__main__":
    main()

