#!/usr/bin/env bash
# ValueStrata: build the engine and the benchmark, build the baselines, ask the optimizer for ValueStrata's
# configuration, and load and run one workload. See README.md.
#
#   ./run.sh build                     ValueStrata and the TerarkDB baseline (bench_terark)
#   ./run.sh baselines                 RocksDB, BlobDB, BlobDB+M (bench_rocksdb) and DiffKV (bench_diffkv)
#   ./run.sh config [options]          print ValueStrata's configuration for a workload
#   ./run.sh run [options] [-- flags]  load and run one workload; extra flags go to the benchmark
#
# Options of config and run:
#   --workload W   J (default), A-I, ycsb-a ... ycsb-f, udb, zippydb, up2x, linkbench
#   --system S     ours (default), terark, rocksdb, blobdb, memento, diffkv          (run only)
#   --keys N       keys loaded (default 25000000, about 103 GB)
#   --ops N        measured operations (default 1000000), after 100000 warm-up operations
#   --db DIR       store directory (default ./db); a previous store there is deleted first
#   --pause S      seconds between the load and the test (default 900, as in the paper)  (run only)
#   --buffered     buffered I/O instead of direct I/O                                    (run only)
#   --memcap GB    buffered I/O under a cgroup memory cap of GB (systemd-run), with jemalloc (run only)
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)
BIN=$ROOT/build/bin
JOBS=${JOBS:-$(nproc)}

die() { echo "run.sh: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------------------------
build_engine() {
  mkdir -p "$BIN"
  # the engine's third-party libraries are git submodules
  local sub
  for sub in gflags lz4 snappy zlib zstd; do
    [ -e "engine/third-party/$sub/.git" ] || git submodule update --init "engine/third-party/$sub"
  done
  # the engine as a static library (engine/build/libterarkdb.a and its compression libraries)
  cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DWITH_TESTS=OFF -DWITH_TOOLS=ON -DWITH_ZENFS=OFF \
    -DWITH_TERARK_ZIP=OFF -DWITH_JEMALLOC=OFF -DWITH_BYTEDANCE_METRICS=OFF -DPORTABLE=OFF
  make -C engine/build terarkdb -j"$JOBS"
  # the benchmark driver of ValueStrata (--system=ours) and TerarkDB (--system=terark)
  local T=engine/build
  g++ -std=c++17 -O2 -DNDEBUG -g -Iengine/include -Iengine -Ibench bench/bench_terark.cc \
    $T/libterarkdb.a $T/lib/libsnappy.a $T/lib/liblz4.a $T/lib/libzstd.a $T/lib/libz.a $T/lib/libbz2.a \
    -lgflags -lpthread -ldl -laio -o "$BIN/bench_terark"
  echo "built $BIN/bench_terark"
}

build_baselines() {
  mkdir -p "$BIN"
  local SRC=baselines/src M=baselines/src/mooselsm F=baselines/src/memento D=baselines/src/diffkv
  mkdir -p "$SRC"
  # MooseLSM (RocksDB 8.9 with Moose's compaction space), used for RocksDB, BlobDB and BlobDB+M
  if [ ! -d "$M" ]; then
    git clone https://github.com/NTU-Siqiang-Group/MooseLSM.git "$M"
    git -C "$M" checkout -q ede0e34
    git -C "$M" apply "$ROOT/baselines/mooselsm.patch"
  fi
  cmake -S "$M" -B "$M/build" -DCMAKE_BUILD_TYPE=Release -DFAIL_ON_WARNINGS=OFF -DROCKSDB_BUILD_SHARED=OFF \
    -DWITH_TOOLS=OFF -DWITH_BENCHMARK_TOOLS=OFF -DWITH_LIBURING=OFF
  make -C "$M/build" rocksdb -j"$JOBS"
  # Memento range filter (unmodified)
  if [ ! -d "$F" ]; then
    git clone https://github.com/n3slami/Memento_Filter.git "$F"
    git -C "$F" checkout -q ded520c
  fi
  mkdir -p "$F/build"
  gcc -O2 -fPIC -I"$F/include" -c "$F/src/memento.c" -o "$F/build/memento.o"
  gcc -O2 -fPIC -I"$F/include" -c "$F/src/hashutil.c" -o "$F/build/hashutil.o"
  # DiffKV and its RocksDB fork, with our fixes (baselines/diffkv.patch)
  if [ ! -d "$D" ]; then
    git clone https://github.com/ustcadsl/diffkv.git "$D"
    git -C "$D" checkout -q f37ea7c
    git -C "$D" submodule update --init dep/rocksdb
    git -C "$D" apply "$ROOT/baselines/diffkv.patch"
    git -C "$D/dep/rocksdb" apply "$ROOT/baselines/diffkv-rocksdb.patch"
  fi
  cmake -S "$D" -B "$D/build" -DROCKSDB_DIR="$ROOT/$D/dep/rocksdb" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-Wno-error -Wno-deprecated-declarations -faligned-new" -DFAIL_ON_WARNINGS=OFF -DWITH_TESTS=OFF
  make -C "$D/build" diffkv rocksdb -j"$JOBS"
  # benchmark drivers
  local CXX="g++ -std=c++17 -O2 -DNDEBUG -g -fno-rtti"
  $CXX -I"$M/include" -I"$M" -Ibench -I"$F/include" bench/bench_rocksdb.cc "$F/build/memento.o" \
    "$F/build/hashutil.o" "$M/build/librocksdb.a" -lgflags -lpthread -ldl -o "$BIN/bench_rocksdb"
  $CXX -I"$D/include" -I"$D/dep/rocksdb" -I"$D/dep/rocksdb/include" -Ibench bench/bench_diffkv.cc \
    "$D/build/libdiffkv.a" "$D/build/rocksdb/librocksdb.a" -lgflags -lpthread -ldl -o "$BIN/bench_diffkv"
  echo "built $BIN/bench_rocksdb $BIN/bench_diffkv"
}

# LinkBench's range-length distribution: length:weight pairs, written to a 'length weight' table on use.
linkbench_table() {
  sed -n '/^# LINKBENCH_TABLE$/,$p' "$ROOT/run.sh" | tail -n +2 | sed 's/^# //' | tr ' ' '\n' | tr ':' ' ' > "$1"
}

# ---------------------------------------------------------------------------------------------------------------
# Workloads: WL = benchmark flags, OPT = the optimizer's view of the same workload
# ---------------------------------------------------------------------------------------------------------------
workload() {
  local w=$1 r s
  OPT=""
  case "$w" in
    J) WL="--read_ratio=0.33 --scan_ratio=0.33"; OPT="--read_ratio=0.33 --scan_ratio=0.33 --update_ratio=0.33" ;;
    A) r=0.01; s=0.98 ;;  B) r=0.01; s=0.01 ;;  C) r=0.98; s=0.01 ;;
    D) r=0.49; s=0.49 ;;  E) r=0.49; s=0.02 ;;  F) r=0.02; s=0.49 ;;
    G) r=0.2;  s=0.4  ;;  H) r=0.4;  s=0.4  ;;  I) r=0.4;  s=0.2  ;;
    ycsb-a) WL="--read_ratio=0.5 --scan_ratio=0" ;;
    ycsb-b) WL="--read_ratio=0.95 --scan_ratio=0" ;;
    ycsb-c) WL="--read_ratio=1.0 --scan_ratio=0" ;;
    ycsb-d) WL="--read_ratio=0.95 --scan_ratio=0 --insert_ratio=0.05" ;;
    ycsb-e) seq 1 100 | sed 's/$/ 1/' > "$LOGS/ycsb_e_scanlen.txt"
         WL="--read_ratio=0 --scan_ratio=0.95 --insert_ratio=0.05 --scan_len_dist=table:$LOGS/ycsb_e_scanlen.txt" ;;
    ycsb-f) WL="--read_ratio=0.5 --scan_ratio=0 --rmw_ratio=0.5" ;;
    udb) WL="--read_ratio=0.806 --scan_ratio=0.035 --key_model=mixgraph"
         WL+=" --scan_len_dist=0.6:1-1,0.2:2-100,0.1:200-200,0.09:101-1000,0.01:1001-10000" ;;
    zippydb) WL="--read_ratio=0.78 --scan_ratio=0.03 --key_model=mixgraph --scan_len_dist=0.6:1-1,0.35:2-100,0.05:101-1000" ;;
    up2x) WL="--read_ratio=0.0746 --scan_ratio=0.0 --key_model=mixgraph" ;;
    linkbench) linkbench_table "$LOGS/linkbench_scanlen.txt"
         WL="--read_ratio=0.194 --scan_ratio=0.5 --key_model=zipf --zipf_read=0.66 --zipf_scan=0.80 --zipf_write=0.76"
         WL+=" --scan_len_dist=table:$LOGS/linkbench_scanlen.txt" ;;
    *) die "unknown workload $w" ;;
  esac
  case "$w" in [A-I]) WL="--read_ratio=$r --scan_ratio=$s" ;; esac
  case "$w" in ycsb-*) WL+=" --zipf=0.99 --zipf_scramble" ;; esac
  # the optimizer reads the benchmark's flag names; flags that only change how keys are drawn are left out
  if [ -z "$OPT" ]; then
    OPT=$(echo "$WL" | tr ' ' '\n' | grep -vE '^--(zipf_scramble|zipf_read|zipf_scan)(=|$)' | tr '\n' ' ')
  fi
}

# The paper's defaults; flags given later override them (the last value of a flag wins).
COMMON="--value_median=1024 --value_sigma=2.5 --value_cap=16384 --zipf=0.9 --scan_length=16 --block_cache_mb=1024 \
--write_buffer_mb=64 --bloom_bits=10 --max_background_jobs=16 --l1_mb=256 --target_file_mb=64 --warmup_ops=100000 \
--steady_tol=0.10 --report_interval=100000 --verify_scan --workload=both"

optimizer_args() {   # the workload as the optimizer sees it, including workload flags given after --
  local f opt=$OPT
  for f in "${EXTRA[@]}"; do
    case "$f" in --read_ratio=*|--scan_ratio=*) opt=$(echo "$opt" | sed -E 's/--update_ratio=[^ ]*//') ;; esac
  done
  echo "--num_keys=$KEYS --test_ops=$((OPS + 100000)) $opt"
  for f in "${EXTRA[@]}"; do
    case "$f" in
      --read_ratio=*|--scan_ratio=*|--insert_ratio=*|--rmw_ratio=*|--value_median=*|--value_sigma=*|--value_cap=*|\
      --zipf=*|--zipf_write=*|--key_model=*|--scan_length=*|--scan_len_dist=*|--write_buffer_mb=*) echo "$f" ;;
    esac
  done
}

ours_config() {   # prints ValueStrata's bench_terark flags for the workload
  python3 optimizer/valuestrata_optimizer.py $(optimizer_args) --flags-only
}

# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------
CMD=${1:-help}; shift || true
W=J; SYS=ours; KEYS=25000000; OPS=1000000; DB=$ROOT/db; PAUSE=900; DIRECT=true; MEMCAP=""; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --workload) W=$2; shift 2 ;;   --system) SYS=$2; shift 2 ;;
    --keys) KEYS=$2; shift 2 ;;    --ops) OPS=$2; shift 2 ;;
    --db) DB=$2; shift 2 ;;        --pause) PAUSE=$2; shift 2 ;;
    --buffered) DIRECT=false; shift ;;
    --memcap) MEMCAP=$2; DIRECT=false; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) die "unknown option $1 (see the top of run.sh)" ;;
  esac
done
LOGS=$ROOT/logs; mkdir -p "$LOGS"

case "$CMD" in
  build) build_engine ;;
  baselines) build_baselines ;;
  config)
    workload "$W"
    python3 optimizer/valuestrata_optimizer.py $(optimizer_args) ;;
  run)
    workload "$W"
    case "$SYS" in
      ours) bin=bench_terark; flags=$(ours_config) || die "optimizer failed" ;;
      terark) bin=bench_terark; flags="--system=terark --target_blob_file_mb=64 --terark_gc_ratio=0.2" ;;
      rocksdb|blobdb|memento) bin=bench_rocksdb; flags="--system=$SYS" ;;
      diffkv) bin=bench_diffkv; flags="--min_blob_size=0 --mid_blob_size=4096" ;;
      *) die "unknown system $SYS" ;;
    esac
    [ -x "$BIN/$bin" ] || die "$BIN/$bin not built (./run.sh build, ./run.sh baselines)"
    if [ -e "$DB" ]; then   # delete only a previous store, never an unrelated directory
      if [ -e "$DB/CURRENT" ] || [ -z "$(ls -A "$DB")" ]; then rm -rf "$DB"; else die "$DB exists and is not a store"; fi
    fi
    log=$LOGS/$W-$SYS-$(date +%Y%m%d-%H%M%S).log
    args=($COMMON --num_keys="$KEYS" --ops="$OPS" --direct_io="$DIRECT" --pause_before_test_s="$PAUSE" $flags $WL
          --path="$DB" "${EXTRA[@]}")
    echo "$bin ${args[*]}" | tee "$log"
    pre=()
    if [ -n "$MEMCAP" ]; then
      je=$(ldconfig -p | awk '/libjemalloc\.so\.2 /{print $NF; exit}')
      [ -n "$je" ] || die "--memcap runs with jemalloc (libjemalloc2), which is not installed"
      pre=(systemd-run --user --scope --quiet -p MemoryMax="${MEMCAP}G" -p MemorySwapMax=0 env LD_PRELOAD="$je")
    fi
    "${pre[@]}" "$BIN/$bin" "${args[@]}" < /dev/null >> "$log" 2>&1 || echo "benchmark exited with status $?"
    echo "log: $log"
    grep -E "^test: |VERIFY" "$log" || true ;;
  *) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
exit 0

# LINKBENCH_TABLE
# 0:1521744 1:2120568 2:379667 3:226228 4:131126 5:84383 6:58993 7:44615 8:36428 9:29912 10:23999 11:20636 12:18828
# 13:17039 14:15652 15:15650 16:15441 17:15082 18:25600 19:68479 20:86448 21:4181 22:3691 23:3839 24:3301 25:3345
# 26:3058 27:3003 28:2873 29:3147 30:3094 31:2703 32:2576 33:2480 34:2525 35:2405 36:2403 37:2899 38:4867 39:8203
# 40:7009 41:669 42:775 43:856 44:730 45:813 46:884 47:718 48:688 49:832 50:669 51:693 52:697 53:652 54:613 55:817
# 56:676 57:537 58:680 59:587 60:349 61:349 62:480 63:368 64:459 65:374 66:310 67:294 68:431 69:489 70:418 71:390
# 72:555 73:671 74:638 75:689 76:595 77:528 78:590 79:324 80:192 81:197 82:143 83:220 84:240 85:188 86:377 87:239
# 88:239 89:244 90:200 91:238 92:219 93:146 94:180 95:201 96:171 97:171 98:218 99:206 100:172 101:216 102:282 103:240
# 104:262 105:155 106:147 107:40 108:77 109:70 110:52 111:64 112:61 113:61 114:54 115:74 116:51 117:51 118:50 119:87
# 120:97 121:101 122:81 123:56 124:43 125:83 126:90 127:63 128:33 129:41 130:68 131:15 132:27 133:66 134:50 135:23
# 136:25 137:47 138:9 139:74 140:117 141:60 142:51 143:25 144:24 145:29 146:10 147:3 148:8 149:11 150:9 151:14 152:14
# 153:13 154:5 155:18 156:11 157:22 158:18 159:45 160:13 161:21 162:9 163:12 164:12 165:12 166:5 167:21 168:17 169:17
# 170:21 171:13 172:13 173:3 174:7 175:11 176:4 177:6 178:10 179:26 180:7 181:6 182:19 183:22 184:9 185:5 186:9 187:13
# 188:6 189:7 190:6 191:10 192:8 193:17 194:22 195:26 196:16 197:17 198:13 199:12 200:5 201:14 202:12 203:10 204:8
# 205:8 206:1 207:6 208:8 209:10 210:12 211:4 212:12 213:12 214:12 215:27 216:10 217:7 218:19 219:45 220:19 221:5
# 222:15 223:24 224:31 225:7 226:41 227:16 228:20 229:19 230:13 231:6 232:53 233:34 234:30 235:21 236:6 237:28 238:7
# 239:6 240:5 241:8 242:5 243:2 244:10 245:13 246:2 247:6 248:4 249:12 250:2 251:9 252:5 253:9 254:11 255:10 256:8
# 257:7 258:6 259:6 260:3 261:6 262:11 263:9 264:6 265:11 266:5 267:9 268:6 269:5 270:13 271:6 272:5 273:4 274:7 276:7
# 277:3 278:8 279:2 280:7 281:9 282:9 283:4 284:3 285:10 286:22 287:17 288:4 289:2 290:6 291:5 292:2 293:7 294:3 295:9
# 296:7 297:9 298:8 299:18 300:9 301:10 302:13 303:5 304:30 305:34 306:21 307:28 308:24 309:35 310:16 311:38 312:21
# 313:17 314:9 315:25 316:15 317:11 318:39 319:3 320:28 321:24 322:21 323:12 324:9 325:24 326:5 327:2 328:9 329:5 330:2
# 331:2 332:4 333:4 334:7 335:6 336:17 337:20 338:12 339:4 340:8 341:7 342:7 343:10 344:1 345:4 346:2 347:4 348:6 349:3
# 350:8 351:7 352:10 354:1 355:7 356:1 357:7 358:1 359:3 360:8 361:5 362:5 363:7 364:9 365:4 366:2 367:21 368:6 369:4
# 370:6 371:1 372:10 373:6 374:5 376:8 377:1 378:2 379:2 380:5 381:4 382:10 383:9 384:14 385:7 386:8 387:6 389:8 390:5
# 391:2 392:4 393:4 394:2 395:9 396:2 397:3 398:4 399:2 400:3 402:4 403:1 404:3 405:5 406:2 407:2 408:10 409:9 410:7
# 411:4 412:1 413:6 414:5 415:5 418:14 419:9 420:2 421:1 422:3 423:11 424:3 426:4 427:4 428:15 429:3 430:27 431:7 432:5
# 434:10 435:4 436:8 437:3 438:4 439:4 440:2 442:4 443:4 444:3 445:7 446:10 447:19 448:9 449:40 450:15 451:10 452:13
# 453:22 454:2 455:6 456:5 457:3 458:8 459:9 460:1 461:1 462:7 463:4 464:1 465:2 467:7 468:6 470:4 471:3 472:25 473:12
# 474:16 475:2 476:9 477:3 478:11 479:9 480:12 481:7 482:5 483:3 484:2 486:5 487:4 488:2 489:6 490:1 491:5 492:6 494:2
# 495:1 497:3 498:3 499:3 502:6 503:2 505:3 506:1 507:13 508:12 509:6 510:5 513:1 515:4 517:2 519:9 520:18 521:13
# 522:23 523:15 524:31 525:2 526:6 527:4 528:17 529:25 530:14 531:12 532:25 533:24 534:15 535:6 536:3 537:9 538:6 539:8
# 540:3 542:4 544:4 545:4 546:4 550:2 552:4 553:1 555:3 557:6 559:4 560:2 561:3 562:1 563:15 564:13 565:12 567:8 568:4
# 569:7 571:2 573:5 575:3 577:9 578:1 579:5 581:4 582:2 583:4 584:3 585:4 587:17 588:8 591:5 593:5 594:2 595:5 597:2
# 599:2 600:4 603:4 606:6 607:2 608:4 609:1 610:4 611:1 612:2 613:2 614:1 615:1 617:2 618:1 619:4 620:1 622:8 624:4
# 626:3 628:4 630:4 632:6 634:2 637:4 639:5 641:4 643:3 646:2 647:4 648:3 649:1 650:6 653:3 655:3 658:6 660:4 662:2
# 664:1 665:10 667:2 668:6 670:2 672:5 675:3 676:3 677:1 681:1 682:12 685:4 687:5 690:10 693:3 695:8 696:5 698:4 700:6
# 702:2 703:3 704:1 705:3 706:1 709:1 711:3 713:4 715:4 717:1 718:17 719:2 720:3 721:10 722:5 723:2 724:6 725:8 726:4
# 727:27 728:6 729:17 730:19 731:28 732:11 733:4 734:16 735:8 736:6 737:28 738:8 739:23 740:25 741:6 742:30 743:14
# 744:15 745:31 746:13 747:27 748:22 749:24 750:10 751:32 752:12 753:1 754:1 755:10 756:36 757:11 758:1 759:4 760:8
# 761:39 762:20 763:3 764:10 765:2 766:10 769:1 770:13 772:4 773:1 775:1 778:3 779:3 780:3 781:4 782:2 783:4 784:4
# 786:4 787:1 790:11 791:5 793:3 794:2 795:1 796:2 799:5 802:1 803:7 805:4 806:2 808:4 809:1 811:3 814:5 816:1 817:2
# 820:10 823:2 824:4 827:10 831:2 832:2 834:8 835:2 836:2 840:6 843:5 844:3 846:3 850:5 853:3 856:3 860:3 861:7 862:2
# 863:14 867:4 868:2 870:8 871:3 872:1 874:4 877:4 878:3 881:6 883:3 885:1 887:11 888:18 889:4 890:10 891:5 892:1
# 894:11 898:6 899:2 902:5 904:2 905:1 906:1 908:4 913:5 916:5 920:4 921:5 924:5 928:10 931:3 932:5 935:7 939:4 940:1
# 943:4 944:2 947:2 948:4 951:10 955:5 959:5 960:1 962:3 963:1 966:3 970:4 971:1 973:2 974:5 978:5 982:3 983:3 986:4
# 987:3 990:4 994:5 998:11 1001:1 1002:3 1006:7 1007:4 1010:6 1011:2 1014:8 1019:6 1023:8 1028:6 1032:5 1035:2 1036:8
# 1040:7 1044:5 1049:4 1053:10 1054:2 1056:2 1057:1 1062:8 1064:1 1066:10 1070:14 1071:1 1072:3 1076:2 1077:2 1080:4
# 1084:4 1088:4 1089:10 1090:1 1094:3 1097:2 1098:9 1099:7 1103:3 1107:5 1112:4 1116:9 1121:1 1122:1 1127:6 1132:3
# 1135:2 1136:13 1137:5 1138:5 1141:6 1146:4 1147:2 1148:2 1151:7 1152:2 1155:6 1159:2 1160:9 1161:3 1162:1 1165:5
# 1167:1 1169:5 1170:2 1174:7 1178:4 1179:6 1184:1 1185:1 1190:1 1191:2 1195:9 1196:9 1197:1 1198:3 1199:3 1200:8
# 1201:1 1202:6 1205:13 1206:3 1210:7 1211:12 1212:6 1215:4 1218:1 1220:2 1221:1 1224:2 1225:3 1226:3 1231:7 1236:9
# 1242:3 1247:3 1248:2 1253:3 1254:7 1257:1 1258:3 1259:7 1264:7 1269:1 1270:4 1271:1 1275:10 1281:11 1287:4 1293:11
# 1294:13 1299:4 1300:7 1306:7 1308:1 1312:2 1313:2 1317:1 1318:4 1324:7 1330:8 1335:1 1336:4 1337:3 1342:7 1343:2
# 1348:11 1355:9 1362:8 1366:1 1367:3 1374:8 1380:7 1381:4 1386:2 1394:6 1395:18 1396:8 1400:7 1401:2 1407:7 1408:1
# 1414:3 1415:1 1416:1 1421:6 1428:8 1435:4 1442:2 1449:8 1454:1 1455:3 1463:3 1469:4 1470:1 1476:6 1484:3 1485:1
# 1490:4 1491:3 1492:2 1497:6 1505:6 1512:12 1520:5 1527:4 1528:11 1535:8 1536:2 1542:2 1550:4 1551:6 1559:6 1560:3
# 1565:9 1573:2 1581:17 1582:7 1588:2 1589:7 1590:1 1591:4 1597:5 1605:4 1614:6 1615:1 1622:8 1623:2 1631:5 1639:2
# 1640:4 1641:2 1642:8 1643:1 1647:5 1648:1 1656:3 1657:12 1664:1 1672:2 1673:4 1681:4 1690:7 1691:4 1699:8 1709:13
# 1718:13 1726:3 1727:5 1736:1 1737:2 1746:7 1756:5 1757:2 1765:1 1766:3 1767:1 1775:2 1776:10 1785:2 1786:6 1787:5
# 1795:7 1805:5 1814:7 1823:2 1824:6 1825:4 1834:7 1835:2 1844:12 1854:6 1855:3 1864:14 1874:16 1885:3 1886:4 1887:1
# 1897:2 1898:1 1899:4 1908:2 1910:4 1919:2 1920:4 1921:2 1929:1 1930:5 1931:3 1942:3 1943:3 1952:8 1964:7 1965:2
# 1975:4 1976:1 1987:9 1998:5 1999:2 2011:1 2013:1 2022:2 2023:4 2034:2 2035:5 2048:6 2049:4 2060:2 2061:2 2072:5
# 2073:4 2074:5 2083:2 2084:3 2085:1 2098:9 2099:2 2110:3 2111:17 2112:13 2113:11 2124:2 2137:4 2138:2 2139:1 2150:4
# 2163:8 2177:4 2191:5 2192:1 2204:7 2205:5 2218:6 2219:2 2232:4 2233:3 2234:1 2247:5 2248:3 2260:2 2261:3 2275:6
# 2276:2 2290:5 2291:2 2292:1 2305:1 2306:2 2307:1 2318:1 2319:1 2320:5 2322:1 2335:6 2336:3 2349:4 2350:1 2366:4
# 2367:7 2380:8 2381:9 2397:3 2398:1 2412:10 2413:2 2427:2 2444:5 2445:2 2457:4 2458:1 2459:2 2476:12 2477:6 2478:1
# 2479:1 2491:5 2492:13 2493:1 2494:4 2495:35 2496:5 2497:5 2509:11 2527:7 2528:5 2546:14 2547:3 2564:7 2565:9 2581:5
# 2582:1 2599:9 2617:4 2618:1 2619:7 2636:5 2655:15 2675:5 2676:5 2694:5 2695:7 2715:16 2734:7 2737:1 2754:4 2777:8
# 2778:3 2779:14 2780:9 2781:9 2783:15 2785:2 2796:5 2797:4 2818:8 2819:3 2841:6 2843:6 2865:13 2866:1 2886:7 2887:14
# 2888:3 2908:3 2909:8 2932:4 2933:1 2934:3 2952:6 2953:2 2954:2 2955:1 2977:7 3003:12 3026:7 3053:11 3054:4 3055:1
# 3056:2 3076:8 3077:2 3078:12 3103:11 3105:3 3128:10 3129:1 3154:1 3155:8 3180:11 3181:2 3206:5 3207:4 3208:4 3232:9
# 3259:6 3260:4 3288:6 3289:7 3316:8 3317:2 3341:4 3342:11 3369:12 3402:2 3403:2 3405:2 3433:8 3434:3 3435:3 3463:10
# 3496:3 3497:9 3498:3 3527:1 3528:3 3529:1 3530:3 3558:14 3596:3 3597:3 3598:3 3631:12 3632:4 3666:5 3667:3 3669:2
# 3701:7 3703:3 3736:3 3737:1 3738:2 3768:7 3769:10 3770:3 3803:7 3805:9 3840:11 3841:7 3842:2 3877:2 3878:9 3912:1
# 3913:6 3914:3 3952:4 3953:3 3995:11 3996:2 4035:5 4036:8 4077:9 4124:7 4125:8 4163:2 4164:5 4166:4 4209:13 4210:2
# 4211:7 4253:7 4254:8 4299:4 4300:9 4301:5 4350:5 4351:3 4352:1 4353:2 4397:8 4448:7 4449:3 4451:6 4504:6 4505:2
# 4557:15 4560:2 4614:3 4615:12 4617:3 4673:10 4674:6 4728:12 4729:19 4791:7 4792:12 4793:5 4854:7 4855:13 4910:11
# 4911:6 4974:7 4976:4 4977:1 4980:5 5038:11 5039:8 5102:11 5103:7 5171:1 5172:4 5173:1 5174:5 5249:11 5250:5 5251:5
# 5324:3 5325:6 5327:6 5399:1 5400:21 5401:1 5478:8 5479:7 5559:8 5560:3 5646:17 5647:12 5732:16 5733:2 5734:2 5810:6
# 5811:2 5812:1 5813:8 5899:4 5900:9 5901:6 5902:2 5979:7 5980:7 5981:2 5982:5 6081:4 6082:4 6083:4 6084:3 6085:1
# 6181:5 6182:5 6183:1 6184:2 6185:1 6186:3 6187:9 6288:10 6289:8 6408:8 6409:5 6529:8 6530:12 6647:6 6648:10 6650:6
# 6760:9 6761:14 6762:7 6763:1 6765:2 6894:13 6895:8 7036:15 7037:5 7189:1 7190:9 7191:22 7354:12 7355:14 7356:2 7357:2
# 7358:1 7508:6 7509:23 7677:4 7678:14 7680:6 7682:11 7683:2 7853:4 7855:7 7856:6 7857:11 7858:4 7859:7 7860:9 8026:3
# 8027:21 8028:2 8222:6 8223:12 8224:5 8226:6 8433:25 8434:6 8680:36 8956:4 8957:7 8958:23 8959:4 9239:19 9240:3
# 9241:11 9545:9 9546:3 9547:1 9548:9 9549:7 9871:1 9872:6 9873:16 9874:11 9875:3 10000:1513
