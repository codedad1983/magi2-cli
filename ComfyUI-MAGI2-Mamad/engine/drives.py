"""Another drive for the files, when ComfyUI's own is full: 'Load Model' offers those with enough room, and one press adds the folder to ComfyUI's model folders.
It is noted in user/magi2_home/drives.json, so ComfyUI knows it after a restart too. extra_model_paths.yaml stays as it is."""
import json, logging, os, shutil, string, sys

log = logging.getLogger("MAGI-2 Home")
NAME = "ComfyUI-models"
KINDS = "diffusion_models", "text_encoders", "vae", "loras", "latent_upscale_models", "magi2"
REAL = {"ext4", "ext3", "xfs", "btrfs", "zfs", "f2fs", "ntfs", "ntfs3", "fuseblk", "exfat"}        # file systems of real drives, on Linux


def _note():
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "magi2_home", "drives.json")


def _noted():
    try:
        with open(_note(), encoding="utf-8") as f:
            return [p for p in json.load(f) if isinstance(p, str) and os.path.isabs(p)]
    except (OSError, ValueError, TypeError):
        return []


def _roots():
    """Where one may write on each drive."""
    if sys.platform == "win32":
        import ctypes
        kind = ctypes.windll.kernel32.GetDriveTypeW                  # 3: built in, also most SSDs on USB
        return [root for c in string.ascii_uppercase for root in [f"{c}:\\"] if kind(root) == 3]
    roots = [os.path.expanduser("~")]
    try:
        with open("/proc/mounts", encoding="utf-8") as f:
            for line in f:
                _, at, system, *_ = line.split()
                at = at.replace("\\040", " ")
                if system in REAL and not at.startswith(("/boot", "/etc", "/proc", "/sys", "/snap", "/var")) and os.path.isdir(at):
                    roots.append(at)
    except (OSError, ValueError):
        pass
    return [r for r in roots if os.access(r, os.W_OK)]


def _known(folder_paths):
    return {os.path.normcase(os.path.abspath(p)) for p in folder_paths.get_folder_paths("diffusion_models")}


def offers(need):
    """[{path, free}] on drives with room for so many bytes, the one with the most room first. Not where ComfyUI has a folder for the weights already."""
    import folder_paths
    found, used = {}, set()
    for p in folder_paths.get_folder_paths("diffusion_models"):
        while not os.path.isdir(p) and os.path.dirname(p) != p:
            p = os.path.dirname(p)
        try:
            used.add(os.stat(p).st_dev)
        except OSError:
            pass
    for root in _roots():
        try:
            disk, free = os.stat(root).st_dev, shutil.disk_usage(root).free
        except OSError:                                              # locked or unplugged
            continue
        if disk not in used and free >= need:
            found.setdefault(disk, dict(path=os.path.join(root, NAME), free=free))
    return sorted(found.values(), key=lambda x: -x["free"])


def _add(path):
    import folder_paths
    known = _known(folder_paths)
    for kind in KINDS:
        folder = os.path.join(path, kind)
        if kind != "diffusion_models" or os.path.normcase(os.path.abspath(folder)) not in known:
            folder_paths.add_model_folder_path(kind, folder)


def use(path, need=0):
    """path: one of offers(), nothing else. An OSError is for the user."""
    if path not in [x["path"] for x in offers(need)]:
        raise ValueError("This drive is not on the list any more. Reload the page (F5).")
    for kind in KINDS:
        os.makedirs(os.path.join(path, kind), exist_ok=True)
    _add(path)
    note = _note()
    os.makedirs(os.path.dirname(note), exist_ok=True)
    all_ = list(dict.fromkeys([*_noted(), path]))
    with open(note, "w", encoding="utf-8") as f:
        json.dump(all_, f)
    log.info("Model files can also go to %s now.", path)


def _of_darkshark():
    """The folders on other drives that the setup of darkshark's MAGI-2 pack has noted, so that its files need no second download."""
    import folder_paths
    try:
        with open(os.path.join(getattr(folder_paths, "models_dir", ""), "magi2", "location.txt"), encoding="utf-8") as f:
            return [p for line in f if (p := line.strip()) and os.path.isabs(p) and os.path.isdir(p)]
    except (OSError, ValueError):
        return []


def restore():
    """At ComfyUI's start."""
    for path in dict.fromkeys([*_noted(), *_of_darkshark()]):
        _add(path)
