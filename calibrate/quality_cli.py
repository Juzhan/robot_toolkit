"""Offline solve/verify/merge entry point. Never connects to hardware."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quality import (INTRINSICS_SOURCES, merge, normalize, save_overlays, solve, split_roles,
                      verify, write_json)


def _store_calibration(path, doc, state, report, validation):
    """``calibration.json`` for the solved camera, as a capture run writes it (not applied)."""
    from .store import CalibrationStore
    from .tag_cluster import to_plain

    store = CalibrationStore(path)
    store.set_intrinsics(doc['camera'], state['K'], state['dist'], doc['image_size'])
    residual = report.get('pooled_rms_px') if 'tag_poses' in state else None
    entry = store.set_hand_eye(doc['camera'], doc['mode'], state['extrinsic'], residual=residual)
    entry.meta.update(quality_report='report.json', serial=doc.get('serial'), board=doc.get('board'),
                      independent_verified=bool(validation and validation.get('independent_verified')),
                      merged_from=doc.get('merged_from'))
    for key in ('tag_poses', 'scene_board_pose'):
        if key in state:
            entry.meta[key] = to_plain(state[key])
    store.save()


def _merge(args, parser) -> int:
    paths = [Path(value) for value in args.views]
    docs = [json.loads(path.read_text()) for path in paths]
    doc = merge(docs, sources=[path.parent for path in paths], per_run_layout=args.per_run_layout)
    out = Path(args.out)
    write_json(out / 'views.json', doc)
    training, heldout = split_roles(doc)
    state, report = solve(training, args.intrinsics, args.min_views or 24)
    write_json(out / 'solution.json', state)
    validation = None
    if heldout['views']:
        validation = verify(state, heldout, max(8, int(args.verify_views or 8)))
        write_json(out / 'verify.json', validation)
        save_overlays(state, heldout, out / 'verify_overlays')
        report['verification'] = validation
    report['merged_from'] = doc['merged_from']
    write_json(out / 'report.json', report)
    _store_calibration(out / 'calibration.json', doc, state, report, validation)
    save_overlays(state, training, out / 'overlays')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'结果：{out}')
    return 0 if validation is not None and validation['status'] == 'pass' else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['solve', 'verify', 'merge'],
                        help='merge: join several runs of the same camera and untouched target, '
                             'solve on their train views and verify on their verify views')
    parser.add_argument('views', nargs='+', help='native or legacy UR5 views.json (merge: two or more)')
    parser.add_argument('--solution', help='solution.json (required for verify)')
    parser.add_argument('--out', required=True, help='new output directory')
    parser.add_argument('--intrinsics', choices=['auto'] + list(INTRINSICS_SOURCES), default='auto')
    parser.add_argument('--shape', choices=['doc', 'none', 'quadratic', 'fold'], default='doc',
                        help="board deformation model; 'doc' keeps the one in views.json")
    parser.add_argument('--min-views', type=int, default=None)
    parser.add_argument('--verify-views', type=int, default=None, help='merge: held-out views required')
    parser.add_argument('--per-run-layout', action='store_true',
                        help='merge tag runs: solve each run\'s tag poses separately (held tags may '
                             'have shifted between runs); the camera extrinsic stays shared')
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        parser.error('output directory already exists; use a new directory')
    if args.action == 'merge':
        if len(args.views) < 2:
            parser.error('merge needs at least two views.json files')
        return _merge(args, parser)
    if len(args.views) != 1:
        parser.error(f'{args.action} takes one views.json')
    doc = normalize(json.loads(Path(args.views[0]).read_text()))
    if args.shape != 'doc' and args.action == 'solve':
        doc['shape'] = dict(kind=args.shape)
    if args.action == 'solve':
        state, report = solve(doc, args.intrinsics, args.min_views or 27)
    else:
        if not args.solution:
            parser.error('verify requires --solution')
        state = json.loads(Path(args.solution).read_text())
        report = verify(state, doc, args.min_views or 8)
    write_json(out / ('report.json' if args.action == 'solve' else 'verify.json'), report)
    if args.action == 'solve':
        write_json(out / 'solution.json', state)
    save_overlays(state, doc, out / 'overlays')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if args.action == 'solve' or report['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
