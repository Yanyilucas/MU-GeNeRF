# this file is modified from tandem https://github.com/tum-vision/tandem
import argparse
from ast import literal_eval
from os.path import dirname, join
from typing import Tuple

import yaml

DEFAULT_CONFIG_FILE = join(dirname(__file__), "default.yaml")
DATASET_CONFIG_FILES = {
    "df3dv": "dl3dv.yaml",
    "onthego": "onthego.yaml",
    "robustnerf": "robustnerf.yaml",
}
REMOVED_CONFIG_KEYS = frozenset(
    {
        "loss.variance_epsilon",
        "raytrans.tarfeat_from",
        "featextractor.name",
        "dataset.patch_size",
    }
)


def _parse_dict(d, d_out=None, prefix=""):
    if d is None:
        return {}
    d_out = d_out if d_out is not None else {}
    for k, v in d.items():
        if isinstance(v, dict):
            _parse_dict(v, d_out, prefix=prefix + k + ".")
        else:
            if isinstance(v, str):
                try:
                    v = literal_eval(v)  # try to parse
                except (ValueError, SyntaxError):
                    pass  # v is really a string

            if isinstance(v, list):
                v = tuple(v)
            d_out[prefix + k] = v
    if prefix == "":
        return d_out


def load(fname):
    with open(fname, "r") as fp:
        return _parse_dict(yaml.safe_load(fp))


def merge_from_config(config, config_merge,prefix=""):
    for k, v in config_merge.items():
        # assert k in config, f"The key {k} is not in the base config for the merge."
        # if not k in config:
        # print("Add new args {} to config".format(k))
        config[prefix + k] = v


def merge_from_file(config, fname,prefix=""):
    merge_from_config(config, load(fname),prefix)

def merge_from_scene(config, scene):
    fname = join(dirname(__file__),f"{scene}.yaml")
    merge_from_file(config, fname,prefix=f"{scene}.")

def merge_from_list(config, list_merge):
    assert len(list_merge) % 2 == 0, "The list must have key value pairs."
    config_merge = _parse_dict(dict(zip(list_merge[0::2], list_merge[1::2])))
    merge_from_config(config, config_merge)


def validate_config(config):
    removed_keys = sorted(REMOVED_CONFIG_KEYS.intersection(config))
    if removed_keys:
        raise ValueError(
            "Unsupported removed configuration keys: " + ", ".join(removed_keys)
        )


def default():
    return load(DEFAULT_CONFIG_FILE)


def enabled_dataset_names(config):
    return tuple(
        dataset_name
        for dataset_name in DATASET_CONFIG_FILES
        if float(config.get(f"dataset.sampling_weights.{dataset_name}", 0.0)) > 0.0
    )


def merge_dataset_configs(config):
    for filename in DATASET_CONFIG_FILES.values():
        merge_from_file(config, join(dirname(__file__), filename))


def parse_args(
    parser: argparse.ArgumentParser,
) -> Tuple[str, dict, str, argparse.Namespace]:
    args = parser.parse_args()
    config = default()

    config_path = getattr(args, "config", None)
    if config_path is not None:
        merge_from_file(config, config_path)

    opts = getattr(args, "opts", None)
    if opts:
        merge_from_list(config, opts)

    merge_dataset_configs(config)

    if config_path is not None:
        merge_from_file(config, config_path)
    if opts:
        merge_from_list(config, opts)

    legacy_scene_configs = config.get("legacy_scene_configs", []) or []
    for scene in legacy_scene_configs:
        merge_from_scene(config, scene)
    config = _parse_dict(config)

    if opts:
        merge_from_list(config, opts)

    # Keep explicit CLI arguments (e.g., --mode) authoritative.
    args_dict = args.__dict__
    for k, v in args_dict.items():
        if k in {"config", "opts"}:
            continue
        if v is not None:
            config[k] = v

    validate_config(config)
    return config


def get_from_path(config_path):
    config = default()
    if config_path is not None:
        merge_from_file(config, config_path)
    merge_dataset_configs(config)
    if config_path is not None:
        merge_from_file(config, config_path)
    validate_config(config)
    return config


def save_yaml(config, file_name):
    hierarchical_dict = dict()
    for k, v in config.items():
        splited_keys = k.split(".")
        current_dict = hierarchical_dict
        last_key = splited_keys.pop()
        for key in splited_keys:
            if key in current_dict.keys():
                current_dict = current_dict[key]
            else:
                current_dict[key] = {}
                current_dict = current_dict[key]
        current_dict[last_key] = v
    with open(file_name, "w") as fp:
        yaml.safe_dump(hierarchical_dict, fp)
