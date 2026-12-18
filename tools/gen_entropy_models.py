"""Extract the R7 semantic model manifest from the fixed AVM defaults.

The independent C extractor includes the original tables and prob.h. Its output
must be compared with manifest.json; it is never a production dependency.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path


def initializer(text, name):
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)
    m = re.search(r'\b' + name + r'\b[^=;]*=\s*\{', text)
    if not m:
        raise ValueError(name)
    start = m.end() - 1
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == '{') - (text[i] == '}')
        if depth == 0:
            return text[start:i + 1]
    raise ValueError('unterminated ' + name)


def rows(body, path=()):
    # A leaf is identified by its paired actual CDFn/PARAn, never array padding.
    m = re.fullmatch(r'\{\s*AVM_CDF(\d+)\(([^)]*)\)\s*,\s*AVM_PARA\1\(([^)]*)\)\s*\}', body, re.S)
    if m:
        n = int(m[1])
        boundaries = [int(x.strip()) for x in m[2].split(',')]
        raw = [int(x.strip()) for x in m[3].split(',')]
        assert len(boundaries) == n - 1 and len(raw) == 3
        bias = [2, 3, 4] if n < 4 else [3, 4, 5]
        state = [32768 - x for x in boundaries] + [0, 0] + [a + b for a, b in zip(raw, bias)]
        yield path, n, state
        return
    depth = 0
    index = 0
    for i, ch in enumerate(body[1:-1], 1):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                yield from rows(body[start:i + 1], path + (index,))
                index += 1


COEFF = [
    ('EOB16', 'eob_multi16'), ('EOB32', 'eob_multi32'), ('EOB64', 'eob_multi64'),
    ('EOB128', 'eob_multi128'), ('EOB256', 'eob_multi256'),
    ('EOB512', 'eob_multi512'), ('EOB1024', 'eob_multi1024'), ('EOB_EXTRA', 'eob_extra'),
    ('BASE_EOB', 'coeff_base_eob_multi'), ('BASE_EOB_UV', 'coeff_base_eob_multi_uv'),
    ('LF_EOB', 'coeff_base_lf_eob_multi'), ('LF_EOB_UV', 'coeff_base_lf_eob_multi_uv'),
    ('BASE', 'coeff_base_multi'), ('BASE_UV', 'coeff_base_multi_uv'),
    ('LF', 'coeff_base_lf_multi'), ('LF_UV', 'coeff_base_lf_multi_uv'),
    ('BR', 'coeff_lps_multi'), ('BR_UV', 'coeff_lps_multi_uv'),
    ('BR_LF', 'coeff_lps_lf_multi'), ('TXB_SKIP', 'txb_skip'),
    ('V_SKIP', 'v_txb_skip'), ('DC_SIGN', 'dc_sign'),
]
MODE = [
    ('SPLIT', 'do_split'), ('RECT', 'rect_type'), ('Y_SET', 'y_mode_set'),
    ('Y_IDX', 'y_mode_idx'), ('Y_OFFSET', 'y_mode_idx_offset'), ('UV', 'uv_mode'),
    ('PALETTE', 'palette_y_mode'), ('INTRA_INTER', 'intra_inter'),
    ('INTER_MODE', 'inter_single_mode'), ('DRL', 'drl'), ('SKIP', 'skip_txfm'),
    ('INTER_TX', 'inter_ext_tx'),
]


def generate(avm, dest, evidence):
    headers = {k: avm / 'av2/common' / ('entropy_inits_' + k + '.h') for k in ('coeffs', 'modes', 'mv')}
    tables = {k: p.read_text() for k, p in headers.items()}
    families = []
    for key, suffix in COEFF:
        name = 'av2_default_' + suffix + '_cdfs'
        entries = list(rows(initializer(tables['coeffs'], name)))
        groups = [[(p, n, s) for p, n, s in entries if p[0] == q] for q in range(4)]
        assert all(len(g) == len(groups[0]) for g in groups)
        families.append((key, name, groups))
    for key, suffix in MODE:
        name = 'default_' + suffix + ('_cdfs' if key == 'SKIP' else '_cdf')
        entries = list(rows(initializer(tables['modes'], name)))
        if key in ('SPLIT', 'RECT', 'DRL'):
            entries = [e for e in entries if e[0][0] == 0]
        if key == 'INTER_TX':
            entries = [e for e in entries if e[0][0] == 3]
        assert entries, key
        families.append((key, name, [entries] * 4))
    nmv = dict((p, (n, s)) for p, n, s in rows(initializer(tables['mv'], 'default_nmv_context')))
    mv_paths = [('MV_SET', [(0,)]), ('MV_CLASS', [(1, 3)]),
                ('MV_LOW', [(4, i) for i in range(2)]), ('MV_CLASS2', [(5,)]),
                ('MV_BITS', [(6, 0, i) for i in range(6)]),
                ('MV_GREATER', [(7, i) for i in range(2)]), ('MV_COL', [(8, i) for i in range(4)])]
    for key, paths in mv_paths:
        entries = [(p, *nmv[p]) for p in paths]
        families.append((key, 'default_nmv_context', [entries] * 4))
    intra_entries = [e for e in rows(initializer(tables['modes'], 'default_intra_ext_tx_cdf'))
                     if e[0][0] == 2 and e[0][1] < 3]
    assert len(intra_entries) == 3 and all(e[1] == 2 for e in intra_entries)
    families.append(('INTRA_TX', 'default_intra_ext_tx_cdf', [intra_entries] * 4))
    for key, name in [('CFL', 'default_cfl_cdf'), ('CFL_INDEX', 'default_cfl_index_cdf'),
                      ('MRL', 'default_mrl_index_cdf'), ('MULTI_MRL', 'default_multi_line_mrl_cdf')]:
        entries = list(rows(initializer(tables['modes'], name)))
        families.append((key, name, [entries] * 4))
    full_entries = [e for e in rows(initializer(tables['modes'], 'default_intra_ext_tx_cdf'))
                    if e[0][0] == 1 and e[0][1] < 3]
    assert len(full_entries) == 3 and all(e[1] == 7 for e in full_entries)
    families.append(('INTRA_TX_FULL', 'default_intra_ext_tx_cdf', [full_entries] * 4))
    for key, name, selected in [
        ('LONG_TX32', 'default_tx_ext_32_cdf', (0,)),
        ('LONG_TX_SHORT', 'default_intra_ext_tx_short_side_cdf', (1, 2)),
    ]:
        entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][0] in selected]
        assert len(entries) == len(selected)
        families.append((key, name, [entries] * 4))
    for key, name, count in [('CFL_SIGN', 'default_cfl_sign_cdf', 1),
                             ('CFL_ALPHA', 'default_cfl_alpha_cdf', 6),
                             ('MHCCP', 'default_cfl_mhccp_switch_cdf', 1),
                             ('MHCCP_DIR', 'default_filter_dir_cdf', 4)]:
        entries = list(rows(initializer(tables['modes'], name)))
        assert len(entries) == count
        families.append((key, name, [entries] * 4))

    # Append these separately from the shared MV families to preserve old IDs.
    # Fixed AVM read_mv() indexes both class sets by precision (HALF=4, QTR=5)
    # and reads all non-small shell offset bits from row zero.
    for key, path, n in [('MV_HALF_CLASS0', (1, 4), 7),
                         ('MV_HALF_CLASS1', (2, 4), 8),
                         ('MV_HALF_BIT6', (6, 0, 6), 2),
                         ('MV_QUARTER_CLASS0', (1, 5), 8),
                         ('MV_QUARTER_CLASS1', (2, 5), 8),
                         ('MV_QUARTER_BIT7', (6, 0, 7), 2)]:
        entry = (path, *nmv[path])
        assert entry[1] == n
        families.append((key, 'default_nmv_context', [[entry]] * 4))
    # Two live logical references compare ranks 0 and 1 with the rank-0
    # node only. Each neighbor-count context trains its own binary state.
    entries = [e for e in rows(initializer(tables['modes'], 'default_single_ref_cdf')) if e[0][1] == 0]
    assert [e[0] for e in entries] == [(0, 0), (1, 0), (2, 0)] and all(e[1] == 2 for e in entries)
    families.append(('SINGLE_REF', 'default_single_ref_cdf', [entries] * 4))
    for key, name, count in [
        ('INTRA_IST', 'default_stx_cdf', 5),
        ('IST_SET_DCT', 'default_most_probable_stx_set_cdf', 1),
        ('IST_SET_ADST', 'default_most_probable_stx_set_cdf_ADST_ADST', 1),
    ]:
        entries = list(rows(initializer(tables['modes'], name)))[:count]
        assert len(entries) == count
        families.append((key, name, [entries] * 4))
    for key, name, paths in [
        ('INTER_LONG_TX32', 'default_tx_ext_32_cdf', [(1,)]),
        ('INTER_LONG_TX16', 'default_inter_ext_tx_short_side_cdf', [(i, 2) for i in range(3)]),
    ]:
        entries = [e for e in rows(initializer(tables['modes'], name)) if e[0] in paths]
        assert [e[0] for e in entries] == paths
        families.append((key, name, [entries] * 4))
    for key, name in [('COMP_INTER', 'default_comp_inter_cdf'),
                      ('COMP_JOINT', 'default_inter_compound_mode_is_joint_cdf'),
                      ('COMP_MODE', 'default_inter_compound_mode_non_joint_type_cdf'),
                      ('VIDEO_DELTA_Q', 'default_delta_q_cdf')]:
        entries = list(rows(initializer(tables['modes'], name)))
        families.append((key, name, [entries] * 4))
    path = (6, 0, 8)
    families.append(('MV_QUARTER_BIT8', 'default_nmv_context', [[(path, *nmv[path])]] * 4))
    name = 'default_switchable_interp_cdf'
    entries = list(rows(initializer(tables['modes'], name)))
    assert len(entries) == 8 and all(entry[1] == 3 for entry in entries)
    families.append(('INTER_FILTER', name, [entries] * 4))
    for key, name, count in [('SKIP_MODE', 'default_skip_mode_cdfs', 3),
                             ('SKIP_DRL', 'default_skip_drl_cdf', 1)]:
        entries = list(rows(initializer(tables['modes'], name)))[:count]
        assert len(entries) == count and all(entry[1] == 2 for entry in entries)
        families.append((key, name, [entries] * 4))
    name = 'default_pc_wiener_restore_cdf'
    entries = list(rows(initializer(tables['modes'], name)))
    assert len(entries) == 1 and entries[0][1] == 2
    families.append(('PC_WIENER', name, [entries] * 4))
    name = 'default_ccso_cdf'
    entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][0] != 0]
    assert len(entries) == 8 and all(entry[1] == 2 for entry in entries)
    families.append(('VIDEO_CCSO', name, [entries] * 4))
    name = 'default_drl_cdf'
    entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][0] == 1]
    assert len(entries) == 5 and all(entry[1] == 2 for entry in entries)
    families.append(('DRL_SECOND', name, [entries] * 4))
    name = 'av2_default_coeff_base_ph_cdfs'
    entries = list(rows(initializer(tables['coeffs'], name)))
    groups = [[e for e in entries if e[0][0] == q] for q in range(4)]
    assert all(len(g) == 5 and all(e[1] == 4 for e in g) for g in groups)
    families.append(('BASE_PARITY', name, groups))
    name = 'default_pb_mv_most_probable_precision_cdf'
    entries = list(rows(initializer(tables['modes'], name)))
    assert len(entries) == 3 and all(e[1] == 2 for e in entries)
    families.append(('PB_MV_MPP', name, [entries] * 4))
    name = 'default_pb_mv_precision_cdf'
    entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][1] == 1]
    assert len(entries) == 2 and all(e[1] == 3 for e in entries)
    families.append(('PB_MV_DOWN', name, [entries] * 4))
    name = 'default_cwp_idx_cdf'
    entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][0] == 0]
    assert len(entries) == 4 and all(e[1] == 2 for e in entries)
    families.append(('CWP_INDEX', name, [entries] * 4))
    name = 'default_stx_cdf'
    entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][0] == 1]
    assert len(entries) == 5 and all(e[1] == 4 for e in entries)
    families.append(('INTER_IST', name, [entries] * 4))
    for key, name, count in [('COMP_MASK_GROUP', 'default_comp_group_idx_cdfs', 12),
                             ('COMP_MASK_TYPE', 'default_compound_type_cdf', 1)]:
        entries = list(rows(initializer(tables['modes'], name)))
        assert len(entries) == count and all(entry[1] == 2 for entry in entries)
        families.append((key, name, [entries] * 4))
    name = 'default_cctx_type_cdf'
    entries = list(rows(initializer(tables['modes'], name)))
    assert len(entries) == 1 and entries[0][1] == 7
    families.append(('CCTX_TYPE', name, [entries] * 4))
    name = 'default_drl_cdf'
    entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][0] == 2]
    assert len(entries) == 5 and all(entry[1] == 2 for entry in entries)
    families.append(('DRL_THIRD', name, [entries] * 4))
    for key, name, count, n in [('INTERINTRA_USE', 'default_interintra_cdf', 4, 2),
                                ('INTERINTRA_PRED', 'default_interintra_mode_cdf', 4, 4),
                                ('INTERINTRA_WEDGE', 'default_wedge_interintra_cdf', 1, 2)]:
        entries = list(rows(initializer(tables['modes'], name)))
        assert len(entries) == count and all(entry[1] == n for entry in entries)
        families.append((key, name, [entries] * 4))
    name = 'default_amvd_mode_cdf'
    entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][0] in (0, 4)]
    assert len(entries) == 6 and all(entry[1] == 2 for entry in entries)
    families.append(('AMVD_MODE', name, [entries] * 4))
    for key, paths in [('AMVD_JOINT', [(9,)]), ('AMVD_MAG', [(10, 0, 0), (10, 1, 0)])]:
        entries = [(path, *nmv[path]) for path in paths]
        families.append((key, 'default_nmv_context', [entries] * 4))
    name = 'default_txfm_do_partition_cdf'
    entries = [entry for entry in rows(initializer(tables['modes'], name)) if entry[0][0] == 0]
    assert len(entries) == 18 and all(entry[1] == 2 for entry in entries)
    families.append(('TX_PART_DO', name, [entries] * 4))
    name = 'default_txfm_4way_partition_type_cdf'
    entries = [entry for entry in rows(initializer(tables['modes'], name)) if entry[0] == (0, 1, 6)]
    assert len(entries) == 1 and entries[0][1] == 7
    families.append(('TX_PART_32', name, [entries] * 4))
    for key, name, count in [('BAWP', 'default_bawp_cdf', 2),
                             ('BAWP_EXPLICIT', 'default_explicit_bawp_cdf', 3),
                             ('BAWP_SCALE', 'default_explicit_bawp_scale_cdf', 1)]:
        entries = list(rows(initializer(tables['modes'], name)))
        assert len(entries) == count and all(entry[1] == 2 for entry in entries)
        families.append((key, name, [entries] * 4))
    for key, name, count, symbols in [
        ('INTER_TX_SET', 'default_inter_tx_type_set_cdf', 24, 2),
        ('INTER_TX_INDEX', 'default_inter_tx_type_idx_cdf', 6, 8),
        ('INTER_TX_OFFSET8', 'default_inter_tx_type_offset_1_cdf', 3, 8),
        ('INTER_TX_OFFSET4', 'default_inter_tx_type_offset_2_cdf', 3, 4),
    ]:
        entries = list(rows(initializer(tables['modes'], name)))
        assert len(entries) == count and all(entry[1] == symbols for entry in entries)
        families.append((key, name, [entries] * 4))
    for key, name, tail, count, symbols in [
        ('COMP_REF0', 'default_comp_ref0_cdf', (0,), 3, 2),
        ('COMP_REF1_SAME_SIDE', 'default_comp_ref1_cdf', (0, 0), 3, 2),
        ('COMP_SAME_MODE', 'default_inter_compound_mode_same_refs_cdf', (), 5, 4),
    ]:
        entries = [e for e in rows(initializer(tables['modes'], name)) if e[0][1:] == tail]
        assert len(entries) == count and all(entry[1] == symbols for entry in entries)
        families.append((key, name, [entries] * 4))
    for key, name, count, symbols in [
        ('WEDGE_QUAD', 'default_wedge_quad_cdf', 1, 4),
        ('WEDGE_ANGLE', 'default_wedge_angle_cdf', 4, 5),
        ('WEDGE_DIST', 'default_wedge_dist_cdf', 1, 4),
        ('WEDGE_DIST_AXIAL', 'default_wedge_dist_cdf2', 1, 3),
    ]:
        entries = list(rows(initializer(tables['modes'], name)))
        assert len(entries) == count and all(entry[1] == symbols for entry in entries)
        families.append((key, name, [entries] * 4))
    dest.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    defines, ns, allq, manifest, checks = [], [], [[] for _ in range(4)], [], []
    base = 0
    for key, name, groups in families:
        defines.append(f'#define SVT_AV2_MODEL_{key} {base}u')
        defines.append(f'#define SVT_AV2_MODEL_{key}_ROWS {len(groups[0])}u')
        for row, (_, n, _) in enumerate(groups[0]):
            ns.append(n)
            for q in range(4):
                path, nn, state = groups[q][row]
                assert nn == n and 2 <= n <= 8
                allq[q].append(state + [0] * (12 - len(state)))
                if name == 'default_nmv_context':
                    fields = ['joint_shell_set_cdf', 'joint_shell_class_cdf_0',
                              'joint_shell_class_cdf_1', 'joint_shell_last_two_classes_cdf',
                              'shell_offset_low_class_cdf', 'shell_offset_class2_cdf',
                              'shell_offset_other_class_cdf', 'col_mv_greater_flags_cdf',
                              'col_mv_index_cdf', 'amvd_joints_cdf']
                    if path[0] == 10:
                        expr = f'{name}.comps[{path[1]}].amvd_indices_cdf'
                    else:
                        expr = name + '.' + fields[path[0]] + ''.join(f'[{i}]' for i in path[1:])
                else:
                    expr = name + ''.join(f'[{i}]' for i in path)
                checks.append(f'check({q}, {base + row}, {n}, {expr});')
                manifest.append(dict(qctx=q, id=base + row, family=key, row=row, source=expr, n=n, state=state))
        base += len(groups[0])
    h = '#ifndef SVT_AV2_ENTROPY_MODEL_DATA_H\n#define SVT_AV2_ENTROPY_MODEL_DATA_H\n#include <stdint.h>\n' + '\n'.join(defines)
    h += f'\n#define SVT_AV2_MODEL_COUNT {base}u\nextern const uint8_t svt_av2_model_nsyms[SVT_AV2_MODEL_COUNT];\nextern const uint16_t svt_av2_model_defaults[4][SVT_AV2_MODEL_COUNT][12];\n#endif\n'
    (dest / 'entropy_model_data.h').write_bytes(h.encode('ascii'))
    c = '/* Generated by tools/gen_entropy_models.py; fixed AVM 966a7d7 defaults. */\n#include "entropy_model_data.h"\n'
    c += 'const uint8_t svt_av2_model_nsyms[SVT_AV2_MODEL_COUNT] = {' + ','.join(map(str, ns)) + '};\n'
    c += 'const uint16_t svt_av2_model_defaults[4][SVT_AV2_MODEL_COUNT][12] = {\n'
    for bank in allq:
        c += '{\n' + ''.join('{' + ','.join(map(str, s)) + '},\n' for s in bank) + '},\n'
    c += '};\n'
    (dest / 'entropy_model_data.c').write_bytes(c.encode('ascii'))
    metadata = {'models': base, 'rows': manifest, 'sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in list(headers.values()) + [avm / 'avm_dsp/prob.h']}}
    (evidence / 'manifest.json').write_text(json.dumps(metadata, indent=2))
    oracle = '#include <stdio.h>\n#include "av2/common/entropy_inits_coeffs.h"\n#include "av2/common/entropy_inits_modes.h"\n#include "av2/common/entropy_inits_mv.h"\n'
    oracle += 'static void check(unsigned q,unsigned id,unsigned n,const avm_cdf_prob *s){printf("%u %u %u",q,id,n);for(unsigned i=0;i<n+4;i++)printf(" %u",(unsigned)s[i]);puts("");}\nint main(void){\n'
    oracle += '\n'.join(checks) + '\nreturn 0;}\n'
    (evidence / 'extract-models.c').write_text(oracle)
    print(json.dumps({'models': base, 'qctx_rows': len(manifest), 'manifest': str(evidence / 'manifest.json')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--avm', type=Path, required=True)
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    a = p.parse_args()
    generate(a.avm, a.dest, a.evidence)
