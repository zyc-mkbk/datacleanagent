"""v28: error evaluation with index-shift correction.

THE BUG THIS FIXES
------------------
modification_log.csv records raw_row_index in the PRE-INSERTION layout. The
`duplicate` and `insert` (label_leakage) operations then add rows to raw, so
every later row shifts. Naively using log index == raw index mismatches ~95%
of chartevents entries.

Verified correction on train (100% match, all 7 tables):
    raw_index = log_index + (number of insert/duplicate ops at index < log_index)
The `<` is strict: variant A (`<=`) gave 80.2%, variant B (`<`) gave 94.9%,
and comparing only the LAST dirty value of multi-injected cells gave 100%.
Cells with multiple injections keep only the final value in raw, so a cell's
dirty_value is the last log entry for that (ri, col).

Everything else follows v21: full accounting (no injection silently dropped),
partial key fallback only when the dirty column is itself part of the key,
duplicate benchmark = that key's row count in ref, natural noise excluded.
"""
from array import array
import csv
import json
import sqlite3
import sys
import time
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)

CACHE_DIR: Path
DS_KEY: str
DS: Path
SPLIT: str
OUT_JSON: Path
LOG: Path
RAW: Path

RAW_TO_OUTPUT = {
    "hosp/patients.csv":      ("demographics.csv",     ["subject_id"]),
    "hosp/admissions.csv":    ("admissions.csv",       ["hadm_id"]),
    "hosp/diagnoses_icd.csv": ("diagnoses.csv",        ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"]),
    "icu/icustays.csv":       ("icu/icustays.csv",     ["stay_id"]),
    "icu/chartevents.csv":    ("icu/chartevents.csv",  ["subject_id", "hadm_id", "stay_id", "charttime", "itemid"]),
    "icu/inputevents.csv":    ("icu/inputevents.csv",  ["subject_id", "hadm_id", "stay_id", "starttime", "itemid"]),
    "icu/outputevents.csv":   ("icu/outputevents.csv", ["subject_id", "hadm_id", "stay_id", "charttime", "itemid"]),
}
INMEM_MAX = 10_000_000

# 干净 key 还原：key 列被注入破坏的行，raw 的完整 key 在 agent 输出里不存在
# （agent 修好了 key）。不还原的话，这批行的非键格会被整片记成 b_missing。
# 默认开启；--no-recover-clean-key 可退回旧口径，与历史 A/B/C/D 对齐。
RECOVER_CLEAN_KEY = True

# 只评「gold 里也存在」的行。
#
# N18 这类数据集的 raw 是 MIMIC 原始表（chartevents 918 万行），gold 是聚合后的
# 659 万行 —— raw 多出来的 259 万行 agent 正确删掉了，但这些行里的注入错误会被
# 记成 b_missing（漏检），把 Det/Rep F1 打到 0.70/0.56，完全是口径造成的假象。
#
# 判据：这一行在 agent 输出里找不到（crow is None），且在 gold 里也找不到
#       -> 它本来就不该出现在结果里，agent 删掉是对的，不算漏检。
# 真正的漏检（gold 里有、agent 删了/没修）会通过 gold 索引判定，继续照常记账。
#
# icu5000 不受影响：它的 1.6pct 日志是事后 diff raw↔gold 得到的，注入错误
# 天然只落在 gold 存在的行上。
EXCLUDE_ROWS_NOT_IN_GOLD = True

# 数值感知的相等判断。
#
# 日志里的 clean_value / dirty_value 是按注入器写入时的原样字符串（'0'、'160'），
# 而 reference 与 agent 输出用的是 python float repr（'0.0'、'160.0'）。
# 纯字符串比对会把**数值完全正确的作答**判成 b_wrong —— 实测 I48 1.6pct 上
# train 14.2% / validation 18.2% 的注入格属于这种纯格式差异。
#
# 打开后：字符串不同但数值相等（'0' vs '0.0'）一律按「相同」处理。
# 默认开启；--string-compare 可退回纯字符串比对，与历史 A/B/C/D 对齐。
NUMERIC_COMPARE = True

# 「正确值」从 log 改从 **gold(reference)** 取。
#
# 背景：纯字符串口径（--string-compare）拿 **log 的 clean_value** 当「这一格该修成什么」
# 的判据，而各档 log 的 clean_value **渲染不同**（4.7pct = MIMIC 原始串 '160'、
# 1.6pct = float repr '160.0'，改成一致后又全部是原始串），
# 而 agent 输出统一是 float repr ⇒ **老口径罚的全是「与 gold 逐字节相同」的做对了的格子**。
# 实测（1.6pct，6 万格抽样）：agent 输出与 gold 逐字节相同 99.97%，
# 但纯字符串口径判它「没修好」的比例高达 95.7%。
#
# ⇒ 打开这个开关后，判据是 **gold 那一列的值** —— 这是唯一的「正确答案」，
#    与 log 怎么渲染无关 ⇒ **跨档绝对可比**。
#
# ⚠️ 取 gold 那一行必须**按行号**（log 的 `raw_row_index` = reference 行号，
#    ref.db 的 rowid = 行号+1），**不能按 key** ——
#    实测 4.7pct 的 inputevents：gold 里有 **2,496 个重复 key / 2,581 条冗余行**
#    ⇒ `get_full` 按 key 查只返回第一行，会拿到「不是这一行」的值。
#
# ⚠️ 默认关闭：打开会改变各档的历史数字（4.7pct 的纯字符串 Rep F1 0.870933 → ~0.98）。
#    数值感知口径（v29）打开前后应当**几乎一致**（log 的 clean_value 与 gold 数值相等；
#    残余差异来自 NaN：agent 写 'nan' 而 log 记空串 ⇒ 数值感知判不等、字符串相等）。
#    这本身就是这个开关的正确性检验。
CLEAN_FROM_GOLD = False


def same_value(a, b):
    """两个 cell 值是否算「相同」。

    字符串完全相同 -> 相同。
    字符串不同但数值相等（'0' vs '0.0'）-> 也算相同（除非关掉 NUMERIC_COMPARE）。
    数值无法解析（分类标签、日期、空串）-> 退回字符串比对。
    """
    if a == b:
        return True
    if not NUMERIC_COMPARE:
        return False
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if fa == fb:                      # 含 inf
        return True
    if fa != fa or fb != fb:          # NaN 不算相等
        return False
    return abs(fa - fb) < 1e-9


def cache_path(raw_file, kind):
    return CACHE_DIR / ("%s__%s__%s.db" % (DS_KEY, raw_file.replace("/", "_"), kind))


def probe_offset_mode(raw_path, cells_by_ri, posl, k=200):
    """**用数据**判定该文件的索引空间：zero 还是 bisect。

    原理：log 登记了「这一格的脏值」，raw 里那一行的该列应当正好等于这个脏值。
          把 log 行号 L 分别按两种映射投到 raw 行号：
              zero  : r = L
              bisect: r = L + bisect_left(posl, L)
          哪个映射命中率高，就是这个文件的真实索引空间。

    ⚠️ **为什么不能用行数猜**（旧判据 `raw 行数 − reference 行数 == insert/dup 条数`
       只在「reference = 注入前的干净表」时成立）：
          · icu5000 4.7pct 恰好相等 ⇒ 碰对了；
          · **i48 的 reference 是「处理后的输出表」（cohort 筛选后）**
            ⇒ 行数对不上 ⇒ 被误判成 zero ⇒ 索引平移修正被关掉 ⇒ **分数是垃圾**。
       ⇒ 改成数据探测后，K29 / icu5000 / i48 **共用这一条逻辑**，不靠任何巧合。

    返回：{'mode': 'zero'|'bisect'|None, 'decided': bool,
           'hit_zero': n, 'n_zero': n, 'hit_bisect': n, 'n_bisect': n}
    """
    out = {'mode': None, 'decided': False, 'hit_zero': 0, 'n_zero': 0,
           'hit_bisect': 0, 'n_bisect': 0, 'n_sample': 0}
    if not cells_by_ri:
        return out
    ris = sorted(cells_by_ri)
    if not ris:
        return out
    step = max(1, len(ris) // k)
    sample = ris[::step][:k]
    need = {}
    for ri in sample:
        for col, dv in cells_by_ri[ri].items():
            if not dv or dv[0] in (None, ''):
                continue
            need.setdefault(ri, []).append((col, dv[0], 'zero'))
            need.setdefault(ri + bisect_left(posl, ri), []).append((col, dv[0], 'bisect'))
    if not need:
        return out
    maxidx = max(need)
    out['n_sample'] = len(need)
    try:
        # 二进制逐行计数（快），只把需要的行做 csv 解析（少）
        with raw_path.open('rb') as f:
            header = next(csv.reader([f.readline().decode('utf-8', 'replace')]))
            idx = {c: i for i, c in enumerate(header)}
            i = -1
            for bline in f:
                i += 1
                if i > maxidx:
                    break
                specs = need.get(i)
                if not specs:
                    continue
                row = next(csv.reader([bline.decode('utf-8', 'replace')]))
                for col, dirty, tag in specs:
                    j = idx.get(col)
                    if j is None or j >= len(row):
                        continue
                    out['n_' + tag] += 1
                    if same_value(row[j], dirty):
                        out['hit_' + tag] += 1
    except (OSError, StopIteration, csv.Error):
        return out
    hz, hb = out['hit_zero'], out['hit_bisect']
    nz, nb = out['n_zero'], out['n_bisect']
    if nz and nb and (hz + hb) >= 20:
        if hz / nz >= 0.9 and hz > hb * 2:
            out['mode'] = 'zero'
            out['decided'] = True
        elif hb / nb >= 0.9 and hb > hz * 2:
            out['mode'] = 'bisect'
            out['decided'] = True
    return out


def probe_gold_mode(ref, cells_by_ri, raw_path, keys, posl, use_zero, k=200):
    """**用数据**判定 reference 的行空间与 log 的行空间是否一致（**比 key**）。

    CLEAN_FROM_GOLD 口径要拿「gold 那一行」的列值当正确答案。历史上按 rowid 取
    （log 的 `raw_row_index` = reference 行号，ref.db 的 rowid = 行号+1），
    这只在「reference 与 log 同源同序」时成立：
      · icu5000 / K29：reference = 注入前的干净表 ⇒ log 行号 == reference 行号 ✓
      · **i48：reference = cohort 筛选后的「处理后输出表」** ⇒ 行号对不上
        （实测 1264 个原生格里只有 **8** 格碰巧对上，行号差最大 **324 万**）
        ⇒ 照旧取 rowid 就会把**随机行**的值当「正确答案」⇒ gold 口径的分数是垃圾。

    ⇒ 判据：reference 第 L 行的 **key** 应当等于 raw 里那一行（log 行号 L 对应的
      那一行）的**干净 key**（被注入改过的 key 列用 log 的 clean_value 还原）。
      命中率高 ⇒ rowid 模式；命中率极低 ⇒ 按 key 查。

    ⚠️ **不能只看「列值 == clean_value」**：注入的列常是**低基数**的
      （insurance / language / expire_flag）⇒ 拿随机行的值也会撞上 ⇒ 命中率虚高
      （实测 i48 的 admissions：rowid 取到的行 **key 全不同（400/400）**，
        但列值命中 59.5% ⇒ 判成「未定」⇒ 退回 rowid ⇒ 依然取错行）。

    ⚠️ **取样必须跨全日志均匀铺开**，不能只取最前面的若干条：
      i48 的 reference 保留了源 raw 开头的行 ⇒ 只取前 200 条会有 **23% 的假命中**
      （实测）⇒ 判定不了「未定」⇒ 退回 rowid ⇒ 依然取到错的行。
    """
    out = {'mode': None, 'decided': False, 'hit': 0, 'n': 0}
    if not cells_by_ri:
        return out
    # 跨全日志均匀取样（dict 的插入序 = log 序 = 行号递增）
    n_all = len(cells_by_ri)
    step = max(1, n_all // max(1, k * 4))
    need = {}
    for i, (L, cols) in enumerate(cells_by_ri.items()):
        if i % step:
            continue
        r = L if use_zero else L + bisect_left(posl, L)
        need[r] = L
        if len(need) >= k:
            break
    if not need:
        return out
    maxidx = max(need)
    try:
        with raw_path.open('rb') as f:
            header = next(csv.reader([f.readline().decode('utf-8', 'replace')]))
            idx = {c: i for i, c in enumerate(header)}
            kidx = [idx.get(c) for c in keys]
            if any(j is None for j in kidx):
                return out
            i = -1
            for bline in f:
                i += 1
                if i > maxidx:
                    break
                L = need.get(i)
                if L is None:
                    continue
                row = next(csv.reader([bline.decode('utf-8', 'replace')]))
                if len(row) <= max(kidx):
                    continue
                cinj = cells_by_ri.get(L, {})
                kt = []
                for j, c in zip(kidx, keys):
                    v = row[j]
                    e = cinj.get(c)
                    if e is not None and e[1] is not None and v != e[1]:
                        v = e[1]          # 还原成干净 key
                    kt.append(v)
                rrow = ref.get_by_rowid(L + 1)
                if rrow is None:
                    continue
                out['n'] += 1
                try:
                    rk = tuple(rrow[ref.cidx[c]] for c in keys)
                except KeyError:
                    continue
                if rk == tuple(kt):
                    out['hit'] += 1
    except (OSError, StopIteration, csv.Error):
        return out
    if out['n'] >= 20:
        if out['hit'] / out['n'] >= 0.9:
            out['mode'] = 'rowid'
            out['decided'] = True
        elif out['hit'] / out['n'] <= 0.1:
            out['mode'] = 'key'
            out['decided'] = True
    return out


def clean_key_of(kt, cinj, ki):
    """还原「干净 key」：key 列被注入破坏时，用 log 里的 clean_value 换回去。"""
    if not cinj:
        return kt
    out = list(kt)
    for c, e in cinj.items():
        i = ki.get(c)
        if i is None:
            continue
        cv = e[1]
        if cv is not None and out[i] != cv:
            out[i] = cv
    return tuple(out)


class DB:
    def __init__(self, path, keys, all_cols):
        self.keys = keys
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA cache_size=-200000")
        self.db_cols = [r[1] for r in self.conn.execute("PRAGMA table_info(data)")]
        self.cidx = {c: i for i, c in enumerate(self.db_cols)}
        self.non_key_cols = [c for c in all_cols if c in self.cidx and c not in keys]
        self.n_rows = self.conn.execute("SELECT COUNT(*) FROM data").fetchone()[0]
        self.kidx = [self.cidx[k] for k in keys]
        wh = " AND ".join('"%s"=?' % k for k in keys)
        self._sql_full = "SELECT %s FROM data WHERE %s" % (
            ",".join('"%s"' % c for c in self.db_cols), wh)
        self._sql_count = "SELECT COUNT(*) FROM data WHERE %s" % wh
        self._sql_nonkey = ("SELECT %s FROM data WHERE %s" % (
            ",".join('"%s"' % c for c in self.non_key_cols), wh)
            if self.non_key_cols else None)
        self._sql_partial = {}
        self._keep_pos = {}
        for o in keys:
            keep = [k for k in keys if k != o]
            self._keep_pos[o] = [keys.index(k) for k in keep]
            self._sql_partial[o] = (
                "SELECT %s FROM data WHERE %s" % (
                    ",".join('"%s"' % c for c in self.db_cols),
                    " AND ".join('"%s"=?' % k for k in keep)), self._keep_pos[o])
        self._mem = None
        self._cnt = None
        self._sub = {}
        if self.n_rows <= INMEM_MAX:
            cur = self.conn.execute(
                "SELECT %s FROM data" % ",".join('"%s"' % c for c in self.db_cols))
            self._mem = {}
            for row in cur:
                self._mem[tuple(row[i] for i in self.kidx)] = row
            self._cnt = {k: 1 for k in self._mem}

    def _sub_index(self, omit_key):
        if omit_key in self._sub:
            return self._sub[omit_key]
        pos = self._keep_pos[omit_key]
        m = defaultdict(list)
        for k, row in self._mem.items():
            m[tuple(k[i] for i in pos)].append(row)
        self._sub[omit_key] = m
        return m

    def get_full(self, kt):
        if self._mem is not None:
            return self._mem.get(kt)
        return self.conn.execute(self._sql_full, kt).fetchone()

    def get_by_rowid(self, n):
        """按 rowid 取一行（**不是**按 key）。

        为什么需要它：`get_full` 按 key 查，**key 不唯一时只返回第一行**。
        实测 4.7pct / 1.6pct 的 inputevents：gold 里有 2,496 个重复 key / 2,581 条冗余行
        ⇒ 按 key 取会拿到「不是这一行」的值。
        log 的 `raw_row_index` 就是 **reference 行号**，而 ref.db 的 rowid = 行号+1
        ⇒ 按行号取才是准确的。

        ⚠️ 一律走 sqlite（rowid 是主键 ⇒ O(1)），**不在内存模式里另建 rowid 索引**：
        chartevents 有 918 万行且走内存模式，再建一份 dict 会让内存翻倍。
        """
        return self.conn.execute(
            "SELECT %s FROM data WHERE rowid=?" % ",".join('"%s"' % c for c in self.db_cols),
            (n,)).fetchone()

    def rows_with_key(self, kt):
        """同 key 的**所有**行（key 模式下用来在重复 key 里挑「值对的那一行」）。"""
        return self.conn.execute(self._sql_full, kt).fetchall()

    def get_nonkey(self, kt):
        if self._mem is not None:
            r = self._mem.get(kt)
            return None if r is None else tuple(r[self.cidx[c]] for c in self.non_key_cols)
        return self.conn.execute(self._sql_nonkey, kt).fetchone()

    def count_key(self, kt):
        if self._cnt is not None:
            return self._cnt.get(kt, 0)
        return self.conn.execute(self._sql_count, kt).fetchone()[0]

    def partial(self, omit_key, kt):
        pos = self._keep_pos[omit_key]
        if self._mem is not None:
            return self._sub_index(omit_key).get(tuple(kt[i] for i in pos), [])
        sql, _ = self._sql_partial[omit_key]
        return self.conn.execute(sql, tuple(kt[i] for i in pos)).fetchall()

    def close(self):
        self.conn.close()


def main():
    t_all = time.time()
    print("Loading mod_log ...", flush=True)

    # 内存优化（v30）：4.7pct 的日志有 3205 万行 / 5.81 GB。
    # 旧写法 `mod_rows = list(csv.DictReader(f))` 会把整份日志连同每行 12 个字段的
    # dict 一次性读进内存 —— 峰值 30 GB，16 GB 的机器直接进 swap 换页，
    # 实测跑到一半 CPU 掉到 15%、几小时出不来。
    # 改成：① 边读边处理，不留整份 list；② 每个注入 cell 只留真正用到的两个值
    #    （dirty_value / clean_value），不存整行 dict。
    # 记账口径完全不变 —— 只是不再保留用不到的字段。

    ins_pos = defaultdict(list)          # raw_file -> ALL insert+dup positions (offset)
    ins_kind = defaultdict(list)         # raw_file -> 'dup'/'leak' parallel to ins_pos
    cell_by_ri = defaultdict(lambda: defaultdict(dict))  # file -> ri -> col -> (dirty, clean)
    n_cell = n_dup = n_ins = 0
    with LOG.open(newline='', encoding='utf-8') as f:
        for e in csv.DictReader(f):
            rf = e['raw_file']
            ri = int(e['raw_row_index'])
            op = e['operation']
            if op == 'cell_update':
                # last log entry for a cell wins: raw keeps only the final value
                cell_by_ri[rf][ri][e['column']] = (e['dirty_value'], e['clean_value'])
                n_cell += 1
            elif op in ('insert', 'duplicate'):
                ins_pos[rf].append(ri)
                ins_kind[rf].append('dup' if op == 'duplicate' else 'leak')
                if op == 'duplicate':
                    n_dup += 1
                else:
                    n_ins += 1
    # ins_pos / ins_kind 是平行的两列（都按日志出现顺序 append）。
    # 排序必须成对做 —— 之前先把 ins_pos 单独 sort 掉，后面再按「已经有序的 posl」
    # 去排 kind，等于恒等排序，kinds 一直保持「日志顺序 = 按 subtype 分组」的形态：
    # 所有 duplicate 在前、所有 label_leak 在后。而 raw 里注入行是按
    # 「同一 raw_row_index 上 dup 先、leak 后」交错的，于是前 N 个注入行全被标成
    # dup，leak 标签整体后移 —— 实测标签正确率只有 76.6%（正好等于 dup 的占比），
    # 后果是「被清掉的泄露行」被记成 leak_kept（假漏检）、「真重复行」被记成
    # dup_removed（假命中），直接扭曲 Det/Rep 的 P 和 R。
    ins_pairs = {}
    for rf, pl in ins_pos.items():
        kl = ins_kind.get(rf, [])
        pairs = sorted(zip(pl, kl), key=lambda p: p[0])
        ins_pairs[rf] = ([p[0] for p in pairs], [p[1] for p in pairs])
    ins_pos = {rf: v[0] for rf, v in ins_pairs.items()}
    ins_kind = {rf: v[1] for rf, v in ins_pairs.items()}
    # pre-insertion index -> raw index (same correction as cell lookups)
    def _shift(rf, lst):
        p = ins_pos.get(rf, [])
        return {i + bisect_left(p, i) for i in lst}
    # Scheme A (validated on train at 100%): an original row with log index L
    # sits at raw index L + bisect_left(pos, L). Invert that into an explicit
    # raw -> log table so the streaming loop never has to invert it (the
    # inverse is NOT raw - bisect_left(pos, raw) once insertions share an index).
    # Raw rows not in the image of the map are the injected rows themselves.
    n_raw_of = {}
    for rf in RAW_TO_OUTPUT:
        rp = DS / SPLIT / "raw" / rf
        n_raw_of[rf] = sum(1 for _ in rp.open(
            newline='', encoding='utf-8')) - 1
    raw2log = {}
    ins_kind_by_raw = {}
    offset_mode = {}
    offset_probe = {}
    gold_probe = {}

    def build_raw2log(rf, n, posl, kindlist, use_zero):
        """raw 行号 ↔ log（原始表）行号的映射。

        ⚠️ **两种索引空间，必须逐文件自动判定，不能写死**：
          A) bisect：raw 里真的多出 duplicate/insert 行
             ⇒ raw 行号 = L + bisect_left(posl, L)
          B) zero ：raw 与 reference 逐行对应
             ⇒ raw 行号 = L
        - **4.7pct 档 = A**（chartevents 多 3,041,189 行 = 1,496,840 dup + 1,544,349 insert）
        - **1.6pct 档 = B**（log 里有 52 万条 duplicate，但 raw **一行没多** ——
          legacy 引擎只记日志没落行）
        ⚠️ 在 B 模式下，log 里的 duplicate/insert 条目**绝不能**当成
        「agent 应该删掉的注入行」—— raw 里根本没有那些行，
        删了反而会误伤基线行（就是账本里 cc 踩的「自伤链条」）。
        """
        if n <= 0:
            return array('i'), bytearray(0), []
        if use_zero:
            # 恒等映射：raw 行号 = log 行号；没有任何「注入行」⇒ kinds 为空
            return array('i', range(n)), bytearray(b'\x01' * n), []
        arr = array('i', [-1]) * n
        used = bytearray(n)
        for L in range(n):
            r = L + bisect_left(posl, L)
            if 0 <= r < n and not used[r]:
                arr[r] = L
                used[r] = 1
        return arr, used, list(kindlist)
    print("  cell_update=%d duplicate=%d insert=%d total=%d"
          % (n_cell, n_dup, n_ins, n_cell + n_dup + n_ins), flush=True)

    T = defaultdict(int)
    per_file = {}
    raw_mismatch = 0

    for raw_file, (out_rel, keys) in RAW_TO_OUTPUT.items():
        raw_path = RAW / raw_file
        cp_codex = cache_path(raw_file, 'codex')
        cp_ref = cache_path(raw_file, 'ref')
        if not (raw_path.exists() and cp_codex.exists() and cp_ref.exists()):
            raise ValueError(f"Missing scoring input or cache: {raw_file}")
        print("\n--- %s ---" % raw_file, flush=True)
        t0 = time.time()
        with raw_path.open(newline='', encoding='utf-8') as f:
            fields = csv.DictReader(f).fieldnames or []
        raw_non_key = [c for c in fields if c not in keys]

        codex = DB(cp_codex, keys, raw_non_key)
        ref = DB(cp_ref, keys, raw_non_key)
        print("  codex=%d(mem=%s) ref=%d(mem=%s)"
              % (codex.n_rows, codex._mem is not None,
                 ref.n_rows, ref._mem is not None), flush=True)

        pos = ins_pos.get(raw_file, [])
        # ── 索引空间自动判定：**数据探测**（zero 还是 bisect）────────────────
        # ⚠️ 旧的行数判据（`raw 行数 − reference 行数 == insert/dup 条数`）只在
        #    「reference = 注入前的干净表」时成立：
        #      · icu5000 4.7pct 恰好相等 ⇒ 碰对了；
        #      · **i48 的 reference 是「处理后的输出表」（cohort 筛选后）**
        #        ⇒ 行数对不上 ⇒ 被误判成 zero ⇒ 索引平移修正被关掉 ⇒ 分数是垃圾。
        #    ⇒ 改成 probe_offset_mode()：抽 log 条目按两种映射投到 raw 行号，
        #       看哪个映射能让 raw 那一行的值真的等于 dirty_value。
        #       K29 / icu5000 / i48 共用这一条逻辑，不靠任何巧合。
        n_raw_this = n_raw_of[raw_file]
        n_ins_log = len(pos)
        extra = n_raw_this - ref.n_rows
        probe = probe_offset_mode(raw_path, cell_by_ri.get(raw_file, {}), pos)
        offset_probe[raw_file] = probe
        if probe['decided']:
            use_zero = (probe['mode'] == 'zero')
            print("  索引空间探测: %s ⇒ %s（zero 命中 %d/%d、bisect 命中 %d/%d）"
                  % (raw_file, probe['mode'], probe['hit_zero'], probe['n_zero'],
                     probe['hit_bisect'], probe['n_bisect']), flush=True)
        else:
            use_zero = (extra == 0)
            if not use_zero and extra != n_ins_log:
                print("  ⚠️ %s: 探测无法判定（zero 命中 %d/%d、bisect 命中 %d/%d），"
                      "退回行数判据：raw 比 reference 多 %d 行 vs log %d 条 insert/dup"
                      % (raw_file, probe['hit_zero'], probe['n_zero'],
                         probe['hit_bisect'], probe['n_bisect'],
                         extra, n_ins_log), flush=True)
                use_zero = True
        offset_mode[raw_file] = "zero" if use_zero else "bisect"
        # ── gold 取值空间探测（只在 CLEAN_FROM_GOLD 口径下有意义）──────────
        # 「正确答案」改从 reference 取时，reference 那一行怎么找？
        # · icu5000 / K29：reference 与 log 同源同序 ⇒ 按 rowid（L+1）就是那一行
        # · **i48**：reference 是 cohort 筛选后的输出表 ⇒ 行号对不上 ⇒ 必须按 key
        # ⇒ 同样用**数据探测**决定，判定结果写进输出 JSON（可审计）。
        gold_mode = 'rowid'
        if CLEAN_FROM_GOLD:
            gp = probe_gold_mode(ref, cell_by_ri.get(raw_file, {}), raw_path,
                                 keys, pos, use_zero)
            gold_probe[raw_file] = gp
            if gp['decided']:
                gold_mode = gp['mode']
            print("  gold 取值空间探测: %s（reference 第 L 行的 key 命中 %d/%d）⇒ %s 模式"
                  % (gp['mode'] or '未定', gp['hit'], gp['n'], gold_mode), flush=True)
        if use_zero and n_ins_log:
            # log 声称有这些 duplicate/insert 行，但 raw 里一行没多 ⇒ 它们没有实体，
            # agent 无从删除 ⇒ 不参与计分（否则会诱导 agent 误删基线行）
            T['injected_rows_not_materialized'] += n_ins_log
        arr, used, kinds_sorted = build_raw2log(
            raw_file, n_raw_this, pos, ins_kind.get(raw_file, []), use_zero)
        raw2log[raw_file] = arr
        ins_kind_by_raw[raw_file] = (used, kinds_sorted, pos, len(kinds_sorted))
        print("  索引空间: %s（raw=%d reference=%d 多出 %d 行 / log insert+dup %d 条）"
              % (offset_mode[raw_file], n_raw_this, ref.n_rows, extra, n_ins_log),
              flush=True)
        cells = cell_by_ri.get(raw_file, {})
        jp = 0
        f_ = defaultdict(int)
        dup_keys = set()
        leak_keys = set()
        get_full = codex.get_full
        ref_nonkey = ref.get_nonkey
        nk_idx = [codex.cidx[c] for c in codex.non_key_cols]
        ref_nk_idx = [ref.cidx[c] for c in ref.non_key_cols]
        ki = {k: i for i, k in enumerate(keys)}
        log_arr = raw2log[raw_file]
        ins_kinds = ins_kind_by_raw[raw_file][1]
        n_ins_rows = len(ins_kinds)

        n_raw = 0
        f_mismatch = 0
        with raw_path.open(newline='', encoding='utf-8') as fh:
            for ri, raw_row in enumerate(csv.DictReader(fh)):
                n_raw += 1
                if n_raw % 3000000 == 0:
                    print("    raw row %d  %.0fs" % (n_raw, time.time() - t0),
                          flush=True)
                kt = tuple(raw_row[c] for c in keys)
                log_ri = log_arr[ri] if ri < len(log_arr) else -1
                if log_ri < 0:
                    # this row IS an injected duplicate / label-leak row:
                    # account for it, never evaluate it as an original row
                    if jp < n_ins_rows:
                        if ins_kinds[jp] == 'dup':
                            dup_keys.add(kt)
                        else:
                            leak_keys.add(kt)
                        jp += 1
                    continue
                cinj = cells.get(log_ri)
                if cinj is not None:
                    for col, e in cinj.items():
                        raw_v = raw_row.get(col, '')
                        if not same_value(raw_v, e[0]):
                            f_mismatch += 1

                crow = get_full(kt)
                used_key = kt
                # ---- 干净 key 还原 ----
                # key 列被注入破坏时（如 stay_hadm_mismatch 改 hadm_id、
                # medication_itemid_alias_split 改 itemid），raw 这一行的完整 key
                # 在 agent 输出里根本不存在 —— agent 修好了 key，它的行用的是原值。
                # 严格查找失败 -> 这一行的非键格全被记成 b_missing（当成漏检），
                # 可 agent 其实修对了。日志里同时存着 clean_value，可以还原
                # 「干净 key」再查一次，把这批格捞回来。
                if crow is None and cinj and RECOVER_CLEAN_KEY:
                    kt_clean = list(kt)
                    dirty_key = False
                    for c, e in cinj.items():
                        i = ki.get(c)
                        if i is None:
                            continue
                        cv = e[1]
                        if cv is not None and kt[i] != cv:
                            kt_clean[i] = cv
                            dirty_key = True
                    if dirty_key:
                        crow = get_full(tuple(kt_clean))
                        used_key = tuple(kt_clean)
                        if crow is not None:
                            f_['crow_recovered'] += 1

                if not cinj:
                    if crow is not None:
                        rrow = ref_nonkey(kt)
                        if rrow is not None:
                            cn = [crow[i] for i in nk_idx]
                            rn = rrow
                            for j, c in enumerate(codex.non_key_cols):
                                rv = raw_row.get(c, '')
                                if not same_value(cn[j], rv):
                                    if same_value(rn[j], rv):
                                        f_['fp_det'] += 1
                                    else:
                                        f_['natural_noise'] += 1
                    continue

                # ---- 只评 gold 里也存在的行 ----
                if EXCLUDE_ROWS_NOT_IN_GOLD and crow is None:
                    # agent 输出里没有这一行。两种可能：
                    #   a) gold 里有、agent 删了/没修  -> 真漏检，照常记 b_missing
                    #   b) gold 里本来就没这行（raw 比 gold 多）-> agent 删对了，不算漏检
                    rrow = ref.get_full(kt)
                    if rrow is None and RECOVER_CLEAN_KEY:
                        kt_g = list(kt)
                        dirty_g = False
                        for c, e in cinj.items():
                            i = ki.get(c)
                            if i is None:
                                continue
                            cv = e[1]
                            if cv is not None and kt[i] != cv:
                                kt_g[i] = cv
                                dirty_g = True
                        if dirty_g:
                            rrow = ref.get_full(tuple(kt_g))
                    if rrow is None:
                        f_['row_not_in_gold'] += 1
                        f_['row_not_in_gold_cells'] += len(cinj)
                        continue

                gold_row = None
                gold_cands = None
                kt_gold = clean_key_of(kt, cinj, ki)
                for col, e in cinj.items():
                    clean_v = e[1]
                    dirty_v = e[0]
                    if CLEAN_FROM_GOLD:
                        # 判据改用 gold(reference) 那一列的值 —— 与 log 怎么渲染无关。
                        # ⚠️ 取 gold 那一行的方式**按探测结果**（probe_gold_mode）：
                        #    · rowid 模式（icu5000 / K29：reference 与 log 同源同序）：
                        #      必须**按行号**取，不能按 key —— 4.7pct 的 inputevents 的 gold
                        #      里有 2,496 个重复 key ⇒ 按 key 只会拿到第一行（可能是别的行）。
                        #      log 的 raw_row_index 就是 reference 行号，ref.db 的 rowid = 行号+1。
                        #    · key 模式（i48：reference 是 cohort 筛选后的输出表 ⇒ 行号对不上）：
                        #      按**干净 key** 查；同 key 有多行时，取「该列值 == clean_value」
                        #      的那一行。
                        if gold_mode == 'rowid':
                            if gold_row is None:
                                gold_row = ref.get_by_rowid(log_ri + 1)
                                if gold_row is None:
                                    gold_row = ref.get_full(used_key)   # 兜底
                        else:
                            if gold_cands is None:
                                gold_cands = ref.rows_with_key(kt_gold) or ()
                            gold_row = None
                            gi = ref.cidx.get(col)
                            for gr in gold_cands:
                                if gi is not None and same_value(gr[gi], clean_v):
                                    gold_row = gr
                                    break
                            if gold_row is None and gold_cands:
                                gold_row = gold_cands[0]
                        if gold_row is not None and col in ref.cidx:
                            gv = gold_row[ref.cidx[col]]
                            if gv is not None:
                                clean_v = gv
                                f_['clean_from_gold_cells'] += 1
                    if col in codex.cidx:
                        if col in keys:
                            f_['kcol_inj'] += 1
                            if crow is not None:
                                f_['kcol_strict_hit'] += 1
                                cv = crow[codex.cidx[col]]
                            else:
                                cands = codex.partial(col, kt)
                                if not cands:
                                    f_['b_missing'] += 1
                                    continue
                                f_['kcol_partial_hit'] += 1
                                ci = codex.cidx[col]
                                cv = None
                                for r in cands:
                                    if r[ci] == clean_v:
                                        cv = r[ci]
                                        break
                                if cv is None:
                                    cv = cands[0][ci]
                        else:
                            if crow is not None:
                                f_['ncol_strict_hit'] += 1
                                cv = crow[codex.cidx[col]]
                            else:
                                f_['ncol_strict_miss'] += 1
                                f_['b_missing'] += 1
                                continue
                    else:
                        f_['b_missing'] += 1
                        continue

                    if same_value(cv, clean_v):
                        f_['b_clean'] += 1
                    elif same_value(cv, dirty_v):
                        f_['b_dirty'] += 1
                    else:
                        f_['b_wrong'] += 1

        # ---- duplicates, benchmarked against ref's count for that key ----
        ref_count = ref.count_key
        for kt in dup_keys:
            n_codex = codex.count_key(kt)
            n_ref = ref_count(kt)
            if n_codex == n_ref:
                f_['dup_removed'] += 1
            elif n_codex > n_ref:
                f_['dup_kept'] += 1
            elif n_codex == 0:
                f_['dup_row_gone'] += 1
            else:
                f_['dup_row_short'] += 1

        # ---- label-leakage inserted rows: removed if codex row absent ----
        for kt in leak_keys:
            if codex.count_key(kt) == 0:
                f_['leak_removed'] += 1
            else:
                f_['leak_kept'] += 1

        for k in ('b_clean', 'b_dirty', 'b_wrong', 'b_missing',
                  'dup_removed', 'dup_kept', 'dup_row_gone', 'dup_row_short',
                  'leak_removed', 'leak_kept',
                  'fp_det', 'natural_noise', 'kcol_inj', 'kcol_strict_hit',
                  'kcol_partial_hit', 'ncol_strict_hit', 'ncol_strict_miss',
                  'crow_recovered', 'row_not_in_gold', 'row_not_in_gold_cells',
                  'clean_from_gold_cells'):
            T[k] += f_[k]
        per_file[out_rel] = dict(f_)
        per_file[out_rel]['raw_rows'] = n_raw
        per_file[out_rel]['raw_dirty_mismatch'] = f_mismatch
        raw_mismatch += f_mismatch
        print("  cell: clean=%d dirty=%d wrong=%d missing=%d  raw_mismatch=%d"
              % (f_['b_clean'], f_['b_dirty'], f_['b_wrong'], f_['b_missing'],
                 f_mismatch), flush=True)
        print("  dup: removed=%d kept=%d gone=%d short=%d  %.0fs"
              % (f_['dup_removed'], f_['dup_kept'], f_['dup_row_gone'],
                 f_['dup_row_short'], time.time() - t0), flush=True)
        codex.close()
        ref.close()

    n_cell_eval = T['b_clean'] + T['b_dirty'] + T['b_wrong'] + T['b_missing']
    n_dup_eval = (T['dup_removed'] + T['dup_kept'] + T['dup_row_gone']
                  + T['dup_row_short'] + T['leak_removed'] + T['leak_kept'])

    tp_det = (T['b_clean'] + T['b_wrong'] + T['dup_removed'] + T['leak_removed'])
    fn_det = (T['b_dirty'] + T['b_missing'] + T['dup_kept'] + T['dup_row_gone']
              + T['dup_row_short'] + T['leak_kept'])
    tp_rep = T['b_clean'] + T['dup_removed'] + T['leak_removed']
    fp_rep = (T['b_wrong'] + T['dup_kept'] + T['dup_row_gone']
              + T['dup_row_short'] + T['leak_kept'])

    P_det = tp_det / (tp_det + T['fp_det']) if (tp_det + T['fp_det']) else 0.0
    R_det = tp_det / (tp_det + fn_det) if (tp_det + fn_det) else 0.0
    F1_det = 2 * P_det * R_det / (P_det + R_det) if (P_det + R_det) else 0.0
    cells_mod = tp_det + T['fp_det']
    P_rep = tp_rep / cells_mod if cells_mod else 0.0
    R_rep = tp_rep / (tp_rep + fp_rep + fn_det) if (tp_rep + fp_rep + fn_det) else 0.0
    F1_rep = 2 * P_rep * R_rep / (P_rep + R_rep) if (P_rep + R_rep) else 0.0

    print("\n" + "=" * 66)
    print("%s  --  v29 (index-shift corrected)" % DS.name)
    print("=" * 66)
    print("injected   : cell_update=%d duplicate=%d insert=%d"
          % (n_cell, n_dup, n_ins))
    print("evaluated  : cell=%d  dup=%d" % (n_cell_eval, n_dup_eval))
    print("  excluded (行不在 gold 里，agent 删对): rows=%d cells=%d"
          % (T['row_not_in_gold'], T['row_not_in_gold_cells']))
    print("  clean=%d  dirty=%d  wrong=%d  row_missing=%d"
          % (T['b_clean'], T['b_dirty'], T['b_wrong'], T['b_missing']))
    print("  dup_removed=%d  dup_kept=%d  dup_row_gone=%d  dup_row_short=%d"
          % (T['dup_removed'], T['dup_kept'], T['dup_row_gone'], T['dup_row_short']))
    print("  leak_removed=%d  leak_kept=%d" % (T['leak_removed'], T['leak_kept']))
    print("  FP_det=%d  natural_noise(excluded)=%d  raw_dirty_mismatch=%d"
          % (T['fp_det'], T['natural_noise'], raw_mismatch))
    print("DETECTION  TP=%d FN=%d FP=%d" % (tp_det, fn_det, T['fp_det']))
    print("           P=%.6f R=%.6f F1=%.6f" % (P_det, R_det, F1_det))
    print("REPAIR     TP=%d FN=%d FP=%d" % (tp_rep, fn_det, fp_rep))
    print("           P=%.6f R=%.6f F1=%.6f" % (P_rep, R_rep, F1_rep))
    print("total %.0fs" % (time.time() - t_all))

    out = {
        'dataset': DS.name,
        'note': 'v29: index-shift corrected (raw_idx = log_idx + |inserts<log_idx|); '
                'multi-injected cells use last dirty_value; full accounting; '
                'partial key fallback only for key-column injections; natural noise excluded; '
                'rows absent from both agent output and gold are excluded (not a detection FN); '
                'index space auto-detected per file (zero/bisect) — '
                'log duplicate/insert entries with no entity in raw are NOT scored',
        'recover_clean_key': RECOVER_CLEAN_KEY,
        'exclude_rows_not_in_gold': EXCLUDE_ROWS_NOT_IN_GOLD,
        'numeric_compare': NUMERIC_COMPARE,
        'clean_from_gold': CLEAN_FROM_GOLD,
        'offset_mode': dict(offset_mode),
        'offset_probe': dict(offset_probe),
        'gold_probe': dict(gold_probe),
        'injected_rows_not_materialized': T['injected_rows_not_materialized'],
        'injected': {'cell_update': n_cell, 'duplicate': n_dup, 'insert': n_ins,
                     'total': n_cell + n_dup + n_ins},
        'evaluated': {'cell': n_cell_eval, 'dup': n_dup_eval,
                      'excluded_cells': T['row_not_in_gold_cells'],
                      'excluded_rows': T['row_not_in_gold']},
        'buckets': dict(T),
        'raw_dirty_mismatch': raw_mismatch,
        'detection': {'TP': tp_det, 'FN': fn_det, 'FP': T['fp_det'],
                      'P': P_det, 'R': R_det, 'F1': F1_det},
        'repair': {'TP': tp_rep, 'FN': fn_det, 'FP': fp_rep,
                   'P': P_rep, 'R': R_rep, 'F1': F1_rep},
        'per_file': per_file,
    }
    p = OUT_JSON
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print("saved: %s" % p)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True, help="注入数据集目录（含 test/）")
    ap.add_argument("--cache-dir", required=True, help="本次评分专用的 SQLite 缓存目录")
    ap.add_argument("--ds-key", required=True, help="cache 命名空间")
    ap.add_argument("--split", default="test")
    ap.add_argument("--modification-log", type=Path, help="可选的宿主侧参考列日志，保留原始日志")
    ap.add_argument("--out", required=True, help="输出 json")
    ap.add_argument("--no-recover-clean-key", action="store_true",
                    help="退回旧口径（不还原干净 key），与历史 A/B/C/D 对齐")
    ap.add_argument("--keep-rows-not-in-gold", action="store_true",
                    help="不排除「gold 里也不存在」的行（旧口径，会把 agent 正确删掉的行记成漏检）")
    ap.add_argument("--string-compare", action="store_true",
                    help="退回纯字符串比对（'0' 与 '0.0' 视为不同），与历史 A/B/C/D 对齐")
    ap.add_argument("--clean-from-gold", action="store_true",
                    help="判据改用 gold(reference) 的值，而不是 log 的 clean_value —— "
                         "跨档绝对可比（log 怎么渲染不再影响判定）")
    a = ap.parse_args()
    NUMERIC_COMPARE = not a.string_compare
    CLEAN_FROM_GOLD = a.clean_from_gold
    RECOVER_CLEAN_KEY = not a.no_recover_clean_key
    EXCLUDE_ROWS_NOT_IN_GOLD = not a.keep_rows_not_in_gold
    CACHE_DIR = Path(a.cache_dir)
    DS = Path(a.dataset_dir)
    DS_KEY = a.ds_key
    SPLIT = a.split
    OUT_JSON = Path(a.out)
    LOG = a.modification_log or DS / SPLIT / "modification_log.csv"
    RAW = DS / SPLIT / "raw"
    main()