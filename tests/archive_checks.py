"""Cross-host replay checks. Integer counts and all non-numeric fields stay exact."""


def assert_replay(case, actual, saved, path="root"):
    if isinstance(saved, dict):
        case.assertEqual(set(actual), set(saved), path)
        for key, expected in saved.items():
            assert_replay(case, actual[key], expected, f"{path}.{key}")
    elif isinstance(saved, list):
        case.assertEqual(len(actual), len(saved), path)
        for i, expected in enumerate(saved):
            assert_replay(case, actual[i], expected, f"{path}[{i}]")
    elif isinstance(saved, float):
        case.assertAlmostEqual(actual, saved, delta=1e-9, msg=path)
    else:
        case.assertEqual(actual, saved, path)
