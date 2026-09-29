from .multi_scene import DF3DVDataset
from .legacy_scene import OntheGoDataset, RobustNeRFDataset
from .mix import MultiDataset

dataset_dict = {
    "df3dv": DF3DVDataset,
    "onthego": OntheGoDataset,
    "robustnerf": RobustNeRFDataset,
}
