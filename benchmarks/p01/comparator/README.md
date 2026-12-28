# P01 独立差分器

从 rmsa 根目录运行，仅需 Python 3.10+ 标准库。读取原始结果，不导入 runner、Infernal-GPU 或 rMSA，不运行其中命令，不通过 GPU。输出必须为独立的新目录。自测临时目录位于 work_codex1。

```sh
/usr/bin/python3 -I -B p01/comparator/selftest.py
/usr/bin/python3 -I -B p01/comparator/compare_p01.py --smoke runs/pilot_i_a0_2mb_poll20ms --out work_codex1/example_format
/usr/bin/python3 -I -B p01/comparator/compare_p01.py runs/A runs/F --ref-evidence work_codex1/A_capture --cand-evidence work_codex1/F_capture --out work_codex1/example_diff
```

双目录默认严格，0 为 PASS，1 为 DIFF，2 为 INVALID。--smoke 只接一个目录，成功返回 0 且状态只能是 FORMAT_ONLY，禁止纳入等价或性能验收。单运行检查支持旧 I 直接以 summary.json 为根的结构。双目录运行禁止同一路径。新目录写 result.json，失败另写 first_difference.json，含输入路径、首个分组、原始键和双侧次数或具体完整性错误。按级别和分组名排序，组内按读入顺序举首例。files_changed 与 headers_changed 单报摘要差异。双空列入 double_empty，recall 为 N/A，基线空而候选非空为 NO_REFERENCE 且失败。主比较采用 Counter，分组键保留查询、阶段、轮次、源库、模型和分片。分数与 E 值比较输出精度，不使用浮点容差。精度变化和阈值翻转要求人工定位。

## 与 p01/runner/run_p01.py 的接口

兼容现有 schema_version=1。根目录的 run_manifest.json 需含 target、mode、tier、argv、cpus、inputs、timing.exit_code=0、timing.wall_s、outputs、complete=true，及以 wall_s 保留 6 位小数收尾的 DONE.ok。每个 outputs 项提供 path、bytes、sha256，按当前运行目录重定位并重算。现有 runner 直接 write_text 写 DONE.ok，严格采集端应在文件关闭后同目录临时文件 rename，最后封存下述 evidence.ok。禁止仅凭非空 AFA 或退出码放行。

* I 取 inputs.cm_lib/fasta 的 path、sha256 及 n_models、parallel、jobs、poll_s。igpu_out 内需完整 hits.tbl、refined_hits.tsv、candidates.tsv、summary.json、stream/DONE、各非空流文件、refined_parts 下的 manifest、模型 result、regions.json、refined.tbl 与全部块 result 和原生表。验证扫描模型数、首尾时间键、候选与流多重集、总任务数、块索引与区域覆盖、原生 [ok]、Z、反链坐标和全表 17 列加描述。组合表无独立 [ok]，从每块重新校验。原版 refine manifest 的 candidate_cutoff 可为 Infinity，其他接口须标准 JSON。当前要求原版可审计的产物布局，修改物理分块允许，去掉原始表须协商另一种独立证据。
* R 取 inputs.query 的 sha256 和 db0、db1、db2、db0to1、db0to2、cpu、fast，核验 query.fa，解析 rmsa.stdout 的阶段、调用、Nf 输出与最终选择，并查 query.db*.gz、query.*.afa.gz、query.contact.txt 和 query.afa 等现存结果。timing.events 仅给时间线，不能充当原始证据。原版会清理 rmsa_tmp，A1 应在清理前采集。当前 A0 历史目录无法追溯时只做格式或外围核对，不能伪造报告或直接授予严格 PASS。

## 严格采集扩展 v1

--ref-evidence 与 --cand-evidence 指向各自独立的只读采集目录，省略时取对应运行根目录。此扩展是给 AGY 的接入契约，runner 现版尚未生成。采集端在执行前固定预期分片清单，动态分支按实际进入的调用在派发前登记，不从成功文件反推。每个阶段完整落原始文件后登记 done。最后把 evidence.json 的 SHA-256 小写十六进制加 LF 原子发布为 evidence.ok。最小结构示意如下，尖括号项由采集端填值，完整可运行示例参见 selftest.py 的 fixture。

```json
{
  "version": 1,
  "manifest_sha256": "<run_manifest.json SHA-256>",
  "query": "panel_01",
  "seed": 42,
  "threads": {"cpu": 24},
  "assets": {"cm_lib": "<sha256>", "fasta": "<sha256>"},
  "scanned_models": 20,
  "plan": [{"id":"c1","stage":"CYK","round":0,"source":"db1","model":"RF00001","roles":["trace"]}],
  "done": {"c1":{"exit_code":0,"timed_out":false,"files":{"trace":{"path":"raw/c1.jsonl","sha256":"<sha256>"}}}}
}
```

* L0 核对计划与完成集合、每个阶段角色、状态和文件散列，路径相对采集目录，不允许越界。源库、输入、种子、线程、实际命令与模型摘要必须匹配。仅替换运行根路径及 rMSA.pl 入口路径。I 有 scanned_models 与 cm_lib/fasta。R 的 assets 改为 query、db0、db1、db2、db0to1、db0to2 的摘要，组合数据库使用冻结有序清单的摘要。附加工具版本、索引清单可由 runner 另存。计划中 report/a2m/no_alignment 须有 call，取相应 -o 或 -A 参数的文件名含扩展名，逐一核 stdout 调用次数。不同执行后端可用同一逻辑入口。无法确认计划覆盖的阶段不作全链路声明。
* L1 trace 是非空 JSONL，每行如 `{"id":"j=5,d=3","pass":"CYK","operator":">=","value":"0.25","threshold":"0.25","passed":true}`。运算符支持 >、>=、<、<=。用十进制字符串精确表示实际比较操作数，核对判定并严格比较整行对象。扩展的 state、窗口端点、链、pass、模式、raw_bits、校准记录等同样进键。采集端需按冻结小样本和全可信终点计划供数，差分器不从最终命中猜中间分数。若两端同时漏采相同子集，须由外部预冻结计划及覆盖计数发现。
* L2 report 为 457 原始 -o 文本，和 consumed 三列制表文件同分片，逐行核 ! 投影，? 保留在全报告。alignment_report 为每个 qcmsearch -A 的原报告，逐个核对 ! 数和 A2M 行数。qnhmmer 的 nhmmer.a2m 独立。保留结尾 // 与 [ok]、Total CM/HMM hits reported。tblout 读 cmscan 的 17 列加描述及 # [ok]，blast 读 rMSA 的七列 outfmt 6，rfam_map 与 consumed 均为 accession、from、to。每个实际调用独立分片，必须保留空文件。-A 无命中时用 no_alignment 角色保存原始 no alignment saved 消息，禁止用丢失 A2M 代替。
* L3 retrieved 与 representatives 分别存取回和去冗余 FASTA。每次 Nf 调用独立一片，nf 为 fastNf 原 stdout 单个数，decision 为 `{"branch":"first","stop":false}` 等 JSON，可追加阈值、hitnum、并列规则。分支和数值分开比。PLMC 排名及最终选择取自原始 contact 和 stdout。
* L4 a2m 与 final 为原始 A2M 和 query.afa 副本，逐行比较首 token、大小写、gap、插入、顺序和重复。A2M 的小写和点只在检查匹配列宽时忽略。标题描述与原始字节差异另报。final 必须唯一且与运行器原 AFA 相符。
* R 上述命中、取序、代表及比对角色都用同分片 origins 无表头 TSV。每条数据行或 FASTA 记录对应一行 `role TAB 1-based行号 TAB 原始库 TAB 内部序列ID TAB accession.version TAB from TAB to TAB +/-`，用原始有向端点。空角色没有映射行。query 也保留固定来源。重复记录逐条列出，不能按序列字符串逆猜。表和取序行将来源加入多重集键，顺序敏感角色另含行号。禁止缺失、重号或多余映射。物理数据库分片和逻辑 shard ID 变化须先归并为同一冻结逻辑清单。
* 完整性假设是受信的采集端与预登记清单。摘要用于检测意外变动，不能替代对采集端的审计。差分按单查询执行，内存与采集的记录及唯一键数相关。当前实现没有外部排序，正式大库需按冻结逻辑分片做峰值内存试跑。

必测同 ID 换源、少一次重复、反向端点、阈值翻转、缺末片、误空和 Nf 分支。每项通过独立进程运行，重算变更后的摘要，断言准确退出码和首差文件。另验双空、表尾、! 变更、gap、A2M 插入、标题差异和 I 的空流及 DONE 丢失。
