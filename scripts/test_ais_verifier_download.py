"""Exercise guest verifier startup and scoring across read failures."""
from http.client import IncompleteRead
import unittest
from unittest.mock import Mock, call, patch

import requests

from ais_verifier import install_scoring_observer, prepare_guest_verifier, read_guest_file, scoring_requests, scoring_screenshot


class GuestVerifierStartupTests(unittest.TestCase):
    def test_reload_truncates_repair_response_but_both_controls_must_pass(self):
        vm = Mock(address='127.0.0.1', port=9999)
        vm.guest.side_effect = IncompleteRead(b'', 142)
        broken = requests.Response()
        broken.status_code = 500
        broken._content = b"NameError: name '_append_event' is not defined"
        positive = {'returncode': 0, 'output': 'cua-verifier'}
        negative = {'returncode': 3, 'output': 'cua-negative'}
        with patch('ais_verifier.run_bash_once',
                   side_effect=[requests.HTTPError(response=broken), positive, negative]) as run:
            prepare_guest_verifier(vm)
        vm.guest.assert_called_once()
        base = 'http://127.0.0.1:9999'
        self.assertEqual(run.call_args_list, [
            call(base, 'printf cua-verifier', timeout=5),
            call(base, 'printf cua-verifier', timeout=5),
            call(base, 'printf cua-negative >&2; exit 3', timeout=5),
        ])


class GuestFileTests(unittest.TestCase):
    base = 'http://guest'

    def download(self, path):
        # PythonController retries this read, then returns None if all attempts fail.
        for _ in range(2):
            try:
                return requests.post(self.base + '/file', data={'file_path': path}).content
            except requests.exceptions.ChunkedEncodingError:
                continue
        return None

    def test_successful_retry_within_one_download(self):
        responses = [requests.exceptions.ChunkedEncodingError(), Mock(status_code=200, content=b'data')]
        send = Mock(side_effect=responses)
        with patch.object(requests.Session, 'send', lambda *a, **kw: send(*a, **kw)):
            install_scoring_observer()
            with scoring_requests(self.base):
                self.assertEqual(read_guest_file(self.download, 'doc'), b'data')

    def test_another_download_cannot_clear_a_failed_read(self):
        responses = [requests.exceptions.ChunkedEncodingError()] * 2 + [Mock(status_code=200, content=b'')]
        send = Mock(side_effect=responses)
        with patch.object(requests.Session, 'send', lambda *a, **kw: send(*a, **kw)):
            install_scoring_observer()
            with self.assertRaisesRegex(RuntimeError, 'ChunkedEncodingError'), scoring_requests(self.base):
                self.assertIsNone(read_guest_file(self.download, 'doc'))
                self.assertEqual(read_guest_file(self.download, 'other'), b'')

    def test_action_error_still_invalidates_scoring(self):
        def read(path):
            with self.assertRaises(requests.exceptions.ChunkedEncodingError):
                requests.post(self.base + '/setup/execute')
            return b'data'

        send = Mock(side_effect=requests.exceptions.ChunkedEncodingError)
        with patch.object(requests.Session, 'send', lambda *a, **kw: send(*a, **kw)):
            install_scoring_observer()
            with self.assertRaisesRegex(RuntimeError, '/setup/execute'), scoring_requests(self.base):
                read_guest_file(read, 'doc')

    def test_recovered_screenshot_clears_only_its_own_timeout(self):
        def recover():
            with scoring_screenshot():
                with self.assertRaises(requests.ReadTimeout):
                    requests.get(self.base + '/screenshot')
                return requests.post(self.base + '/execute').content

        responses = [requests.ReadTimeout(), Mock(status_code=200, content=b'frame')]
        send = Mock(side_effect=[*responses, requests.ReadTimeout(), *responses])
        with patch.object(requests.Session, 'send', lambda *a, **kw: send(*a, **kw)):
            install_scoring_observer()
            with scoring_requests(self.base):
                self.assertEqual(recover(), b'frame')
            with self.assertRaisesRegex(RuntimeError, '/setup/execute'), scoring_requests(self.base):
                with self.assertRaises(requests.ReadTimeout):
                    requests.post(self.base + '/setup/execute')
                self.assertEqual(recover(), b'frame')

    def test_unrecovered_screenshot_invalidates_score_even_if_caught(self):
        with self.assertRaisesRegex(RuntimeError, 'guest screenshot ValueError'), scoring_requests(self.base):
            with self.assertRaises(ValueError), scoring_screenshot():
                raise ValueError('corrupt image')


if __name__ == '__main__':
    unittest.main()
