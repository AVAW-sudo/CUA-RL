"""Compare recovered screenshots with native frames on three concurrent warm OSWorld guests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import patch

from ais_vm_check import ROOT, Qemu, VM, build_sft_template, scratch_root
from ais_worker_cache import stage_worker


PAGES = ('appearance', 'downloads', 'languages')


def prepare(pair):
    from ais_osworld_worker import AisScreenshotController, DesktopSession

    index, vm = pair
    vm.wait_desktop(240, 'ready.png', read_timeout=25)
    vm.guest("import subprocess, sys; subprocess.Popen(['google-chrome', '--start-maximized', sys.argv[1]], "
             "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)",
             'chrome://settings/' + PAGES[index])
    vm.guest("import pyautogui, sys, time; time.sleep(4); pyautogui.click(34, 63); pyautogui.press('escape'); "
             "pyautogui.click(600, 530); pyautogui.moveTo(int(sys.argv[1]), 63)", str(34 + index * 30))
    client = AisScreenshotController('Ubuntu', vm.address, vm.port)
    client.owner = DesktopSession(None, 420)
    client.owner.guests['current'] = vm
    return client


def compare(client, index, barrier):
    import requests
    from PIL import Image, ImageChops
    url = client.http_server + '/screenshot'
    with requests.Session() as http:
        def reference():
            response = http.get(url, timeout=60)
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as img:
                return img.convert('RGB')

        for attempt in range(1, 7):
            before = reference()
            if attempt == 1:
                barrier.wait(timeout=120)
            with patch.object(client, '_read_console_screenshot', wraps=client._read_console_screenshot) as console, \
                    patch.object(client, '_read_x11_screenshot', side_effect=AssertionError('QEMU recovery failed')):
                start = time.monotonic()
                frame = client.get_screenshot()
                elapsed = time.monotonic() - start
                console.assert_called_once_with(client.owner.guests['current'])
            after = reference()
            with Image.open(io.BytesIO(frame)) as png:
                recovered = png.convert('RGB')
            for label, native in [('before', before), ('after', after)]:
                if recovered.size == native.size and ImageChops.difference(native, recovered).getbbox() is None:
                    return dict(page=PAGES[index], size=recovered.size, matched_native=label,
                                attempt=attempt, elapsed_seconds=round(elapsed, 3))
    raise AssertionError(f'No pixel-exact native frame on Chrome {PAGES[index]} after six captures')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=ROOT / 'data/osworld-vm/Ubuntu.qcow2')
    parser.add_argument('--report', type=Path, required=True, help='New JSON file for the result')
    args = parser.parse_args()
    image = args.image.resolve(strict=True)
    manifest = Path(os.getenv('CUA_WORKER_MANIFEST', ROOT.parents[1] / 'ENV/cache/ais-osworld-worker/manifest.json'))
    runtime, _ = stage_worker(manifest)
    source = runtime / 'SCALE-CUA'
    sys.path[1:1] = map(str, (source / 'scalecua_rl/worker/src', source / 'osworld_eval',
                             source / 'osworld_env/worker', runtime / 'site'))
    import requests

    def short_read(url, **kwargs):
        # Send the real request. The guest may still be capturing when QEMU recovery starts.
        kwargs['timeout'] = (2, 0.05)
        original_get(url, **kwargs)
        raise AssertionError(f'The primary GET unexpectedly finished within 50 ms: {url}')

    original_get = requests.get
    result = dict(passed=False, primary_read_timeout_seconds=0.05, guests=3, vcpus_per_guest=4,
                  ram_mib_per_guest=4096, accelerator='tcg')
    with args.report.open('x') as report:
        try:
            with tempfile.TemporaryDirectory(prefix='cua-grpo-frames-', dir=scratch_root()) as tmp, ExitStack() as cleanup:
                root = Path(tmp)
                template, evidence = root / 'warm', root / 'audit'
                template.mkdir()
                evidence.mkdir()
                build_sft_template(image, template, evidence, cpus=4, ram=4096)
                qemu = Qemu(Path(os.environ['CUA_QEMU_PREFIX']) if os.getenv('CUA_QEMU_PREFIX') else None)
                vms = []
                for i in range(len(PAGES)):
                    vm = VM(qemu, root, root, i)
                    cleanup.callback(vm.stop)
                    vm.start(image, 'tcg', 4, 4096, worker_address='127.0.0.1', template=template)
                    vms.append(vm)
                barrier = threading.Barrier(len(vms))
                with ThreadPoolExecutor(len(vms)) as pool:
                    clients = list(pool.map(prepare, enumerate(vms)))
                    with patch.object(requests, 'get', side_effect=short_read):
                        futures = [pool.submit(compare, client, i, barrier) for i, client in enumerate(clients)]
                        result['captures'] = [future.result() for future in futures]
            result['passed'] = True
        except BaseException as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            result['finished_utc'] = datetime.now(timezone.utc).isoformat()
            json.dump(result, report, indent=2)
            report.write('\n')


if __name__ == '__main__':
    main()
