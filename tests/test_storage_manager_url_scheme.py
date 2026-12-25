import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
STORAGE_MANAGER = REPO_ROOT / "training" / "sensenovalm" / "utils" / "storage_manager.py"


def load_storage_manager():
    """Load storage_manager.py by path, stubbing the heavy imports it needs at module level."""
    common = mock.MagicMock()
    common.SingletonMeta = type
    stubs = {
        "torch": mock.MagicMock(),
        "torch.distributed": mock.MagicMock(),
        "safetensors": mock.MagicMock(),
        "safetensors.torch": mock.MagicMock(),
        "sensenovalm": mock.MagicMock(),
        "sensenovalm.utils": mock.MagicMock(),
        "sensenovalm.utils.common": common,
    }
    spec = importlib.util.spec_from_file_location("storage_manager_under_test", STORAGE_MANAGER)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class StorageUrlSchemeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sm = load_storage_manager()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def test_boto3_bucket_keeps_leading_scheme_characters(self) -> None:
        meta = self.sm.get_boto3_meta("s3://sensenova.10.1.2.3/ckpt/x.pt", self.tmp, False)
        self.assertEqual(meta.bucket_name, "sensenova")
        self.assertEqual(meta.file_path, "ckpt/x.pt")

    def test_boto3_bucket_without_scheme_characters(self) -> None:
        meta = self.sm.get_boto3_meta("s3://data-bucket.10.1.2.3/ckpt/x.pt", self.tmp, False)
        self.assertEqual(meta.bucket_name, "data-bucket")
        self.assertEqual(meta.file_path, "ckpt/x.pt")

    def test_volc_bucket_keeps_leading_scheme_characters(self) -> None:
        meta = self.sm.get_volc_meta("vc://cache-bkt.tos-cn-beijing.volces.com/ckpt/x.pt", self.tmp, False)
        self.assertEqual(meta.bucket_name, "cache-bkt")
        self.assertEqual(meta.file_path, "ckpt/x.pt")

    def test_volc_bucket_without_scheme_characters(self) -> None:
        meta = self.sm.get_volc_meta("vc://data-bucket.tos-cn-beijing.volces.com/ckpt/x.pt", self.tmp, False)
        self.assertEqual(meta.bucket_name, "data-bucket")
        self.assertEqual(meta.file_path, "ckpt/x.pt")

    def test_ali_bucket_keeps_leading_scheme_characters(self) -> None:
        meta = self.sm.get_ali_meta("ali://ai-data.oss-cn-hangzhou.aliyuncs.com/ckpt/x.pt", self.tmp, False)
        self.assertEqual(meta.bucket_name, "ai-data")
        self.assertEqual(meta.file_path, "ckpt/x.pt")

    def test_ali_bucket_without_scheme_characters(self) -> None:
        meta = self.sm.get_ali_meta("ali://data-bucket.oss-cn-hangzhou.aliyuncs.com/ckpt/x.pt", self.tmp, False)
        self.assertEqual(meta.bucket_name, "data-bucket")
        self.assertEqual(meta.file_path, "ckpt/x.pt")


if __name__ == "__main__":
    unittest.main()
