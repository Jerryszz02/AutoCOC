import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from autococ.unit_catalog import recognize_card_identity, template_manifest


class UnitCatalogTests(unittest.TestCase):
    def test_battle_portrait_cache_checks_pixels_template_and_version_each_time(self):
        from autococ import unit_catalog as catalog
        cached = catalog._portrait_cached
        cached.cache_clear()
        self.addCleanup(cached.cache_clear)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"face.png"
            rng = np.random.default_rng(714)
            image = rng.integers(0, 256, size=(126, 90, 3), dtype=np.uint8)
            path.write_bytes(cv2.imencode(".png", image[40:76, 20:60])[1].tobytes())
            entry = dict(unit_id="electro_dragon", client_version="19.32.21", version_code=190032022,
                         template_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), surface="battle", path=path.name)
            manifest = dict(client="19.32.21", version_code=190032022, templates=[entry])

            def read(threshold=.94):
                with patch.object(catalog, "template_manifest", return_value=manifest):
                    return recognize_card_identity(image, (0, 0, 90, 126), "troop", root=root,
                                                   threshold=threshold, client_version="19.32.21")

            first = read()
            self.assertEqual(first["unit_id"], "electro_dragon")
            first["evidence"].clear()
            image[:20] = 0  # A changed count header is outside the matched portrait.
            self.assertTrue(read()["evidence"])
            self.assertIsNone(read(1.01)["unit_id"])
            self.assertEqual(cached.cache_info().hits, 2)
            image[30, 10, 1] ^= 1
            read()
            self.assertEqual(cached.cache_info().misses, 2)
            entry["version_code"] += 1
            self.assertIsNone(read()["unit_id"])
            entry["version_code"] -= 1
            path.write_bytes(cv2.imencode(".png", 255-image[40:76, 20:60])[1].tobytes())
            self.assertIsNone(read()["unit_id"])
            self.assertEqual(cached.cache_info().hits, 2)
            entry["template_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertIsNone(read()["unit_id"])
            self.assertEqual(cached.cache_info().misses, 3)
            self.assertEqual(cached.cache_info().maxsize, 192)

    def test_current_manifest_never_falls_back_for_an_unknown_client(self):
        for version in (None, "unknown", "18.647.2"):
            with self.subTest(version=version):
                self.assertEqual(template_manifest(client_version=version)["templates"], [])

    def test_ambiguous_portrait_cannot_be_identified_from_its_position(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.random.default_rng(123).integers(0, 256, size=(126, 90, 3), dtype=np.uint8)
            sample = cv2.imencode(".png", image[40:76, 20:60])[1].tobytes()
            (root / "face.png").write_bytes(sample)
            entry = dict(client_version="19.32.21", version_code=190032022, surface="battle",
                         template_sha256=hashlib.sha256(sample).hexdigest(), path="face.png")
            manifest = dict(client="19.32.21", version_code=190032022,
                            templates=[dict(entry, unit_id=name) for name in ("archer", "healer")])
            (root / "unit_templates_19_32_21.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = recognize_card_identity(image, (0, 0, 90, 126), "troop",
                                             root=root, client_version="19.32.21")
            self.assertEqual(result["reason"], "ambiguous_identity")
            self.assertIsNone(result["unit_id"])
