"""Plan, move and find the files in a named video results folder."""
import os
from pathlib import Path
import re
from threading import Lock


VIDEO_SUFFIXES = frozenset(('.mp4', '.mov', '.m4v', '.avi', '.mkv', '.wmv'))
VIDEO_FILTER = ' '.join(f'*{ext}' for ext in sorted(VIDEO_SUFFIXES))
LEGACY_BACKUP = re.compile(r'.+\.backup-\d{8}_\d{6}-[0-9a-f]{8}\.csv', re.IGNORECASE)
_move_lock = Lock()


def path_key(path):
    return str(path.resolve()).casefold()


def archived_path(video):
    video = Path(video).absolute()
    if video.parent.name.casefold() == video.stem.casefold():
        return video
    return video.parent / video.stem / video.name


def is_video(path):
    return path.suffix.casefold() in VIDEO_SUFFIXES and path.is_file()


def folder_videos(folder):
    return sorted((path for path in Path(folder).absolute().iterdir() if is_video(path)),
                  key=lambda path: (path.name.casefold(), path.name))


def folder_csvs(entries, video_stem):
    return [path for path in entries if path.suffix.casefold() == '.csv' and path.is_file()
            and (path.stem.casefold() == video_stem.casefold() or not LEGACY_BACKUP.fullmatch(path.name))]


def single_video(folder, entries):
    videos = [entry for entry in entries if is_video(entry)]
    if not videos:
        raise ValueError(f'資料夾內缺少支援的影片：{folder}')
    if len(videos) != 1:
        raise ValueError(f'資料夾內有多部影片：{folder}')
    video = videos[0]
    if video.stem.casefold() != folder.name.casefold():
        raise ValueError(f'影片「{video.name}」與資料夾「{folder.name}」不同名。')
    return video


def result_pair(folder):
    folder = Path(folder).absolute()
    entries = list(folder.iterdir())
    video = single_video(folder, entries)
    csvs = folder_csvs(entries, video.stem)
    if not csvs:
        raise ValueError(f'資料夾內缺少 CSV：{folder}')
    if len(csvs) != 1:
        raise ValueError(f'資料夾內有多份 CSV：{folder}')
    if csvs[0].stem.casefold() != video.stem.casefold():
        raise ValueError(f'CSV「{csvs[0].name}」與影片「{video.name}」不同名。')
    return video, csvs[0]


def retry_video(folder):
    folder = Path(folder).absolute()
    entries = list(folder.iterdir())
    video = single_video(folder, entries)
    if (folder_csvs(entries, video.stem) or
            any(path.name.casefold() == video.with_suffix('.csv').name.casefold() for path in entries)):
        raise ValueError(f'資料夾已有 CSV 或同名輸出位置已被占用：{folder}')
    return video


def move_without_replacement(source, destination):
    """Publish or move within one volume, failing if the destination exists."""
    if os.name == 'nt':
        # Windows rename is atomic and refuses to replace an existing destination.
        source.rename(destination)
    else:
        os.link(source, destination)
        try:
            source.unlink()
        except OSError:
            destination.unlink()
            raise


def prepare_video(video):
    video = Path(video).absolute()
    if not is_video(video) or video.is_symlink():
        raise ValueError(f'找不到支援的原始影片檔案：{video}')
    if video.stem.endswith((' ', '.')):
        raise ValueError(f'影片主檔名以空白或句點結尾，Windows 無法使用該資料夾名稱：{video.name}')
    target = archived_path(video)
    if target == video:
        verified = retry_video(video.parent)
        if verified.name != video.name:
            raise ValueError(f'資料夾影片已變更，請重新選擇：{video.parent}')
        return verified

    with _move_lock:
        folder = target.parent
        matches = []
        for neighbor in video.parent.iterdir():
            if neighbor.name.casefold() == folder.name.casefold():
                matches.append(neighbor)
            if (neighbor.name != video.name and neighbor.stem.casefold() == video.stem.casefold()
                    and is_video(neighbor)):
                raise ValueError(f'同名衝突：「{video.name}」和「{neighbor.name}」。請改名後重新加入。')
        created = not matches
        if created:
            folder.mkdir()
        else:
            folder = matches[0]
            if (len(matches) != 1 or folder.is_symlink() or folder.resolve() != folder
                    or not folder.is_dir() or any(folder.iterdir())):
                raise FileExistsError(f'同名資料夾或路徑已被占用：{folder}')
            target = folder / video.name
        try:
            move_without_replacement(video, target)
        except OSError:
            if created:
                try:
                    folder.rmdir()
                except OSError:
                    pass
            raise
    return target
