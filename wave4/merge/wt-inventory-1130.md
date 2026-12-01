# Inventario de D:/tmp para el merge de integ/next-20

Corte principal de rutas **2026-12-01T00:16:24+01:00**. Comprobaciones hasta **2026-12-01T01:05:16+01:00**. Base fija **`bf1224d3284f37f6bf133626d6cba8b245192d88`**.

625 checkouts y exportaciones, 259 bundles Git, 150 almacenes auxiliares, 0 rutas registradas ausentes y 241 directorios de build.
De los checkouts, 475 son worktrees vinculados y 141 comparten el almacén principal de Strix.
El barrido adicional de wave4 de 2026-12-01T00:31:06+01:00 aporta 164 checkouts y bundles.

| Clase de checkouts, exportaciones y bundles | Por contenido | Con las protecciones locales observadas |
| --- | ---: | ---: |
| **DELETE-OK** | 169 | 128 |
| **KEEP-UNTIL-MERGE** | 56 | 50 |
| **KEEP** | 659 | 706 |

La lista posmerge contiene 124 worktrees y 4 bundles, con 3.86 GiB medidos en 52 rutas. Hay 67 builds y 101 bundles sin mención localizada en wave4. Se conservaron todos los archivos y registros.
El índice Git registra además 4.77 GiB de archivos seguidos en 76 rutas de la lista.
La comprobación del estado local de 119 worktrees candidatos queda para la vista previa posmerge.

## Evidencia y alcance

- Se cruzaron los registros de Strix y los almacenes auxiliares con las rutas físicas. Se cubrió el primer nivel de D:/tmp, el registro Git y los hallazgos anidados de wave4. Las rutas de Windows se tradujeron a `/mnt/d/tmp` para leerlas en WSL. El estado `prunable` de Git de WSL se contrastó con la existencia del directorio.
- Se siguieron HEAD y ambos extremos del reflog de cada worktree vinculado. Para las retiradas se comprobaron también las refs privadas, ORIG_HEAD y el estado de operaciones Git. Para clones y almacenes se añadieron refs y reflogs propios. En los bundles se inspeccionaron las refs anunciadas, el pack y sus requisitos. El historial incompleto o inaccesible quedó en KEEP.
- Se comprobó alcance exacto en la base, `git patch-id --stable` sin renombres y con índice completo/binario, y árboles con el mismo identificador. Se recorrió también la ascendencia de un árbol idéntico. El patch-id utiliza las reglas de equivalencia de Git. Los cambios en merges reciben prueba por SHA o árbol.
- READY usa los handoffs de `integ19d` y las entregas que heredó de `integ19b/c` y `integ18b` por instrucción de coordinación. En un checkout o bundle mixto, un commit fuera del lote mantiene toda la ruta en KEEP. [Registro de coordinación](../../ds41-coord.md)
- `qf_hip2` conserva `664bf52b59` y `2dfc6e364f` por la promoción pendiente. Se incluyó el tramo opt-in aceptado `81ad12d1ae..711bbeb9ba`. El candidato `3627f8671a` de CUDA SP4 quedó fuera del lote sustituido por `a14f320c27`, `6aa5ee4779` y `b3ca306b5e`. `rg_widecopy` `daf0050d59` queda pendiente por el fallo del kernel en el ticket RTX. [Registro de coordinación](../../ds41-coord.md)
- Los tamaños de directorio son bloques asignados según `du -s -B1` en WSL. Los bundles muestran el tamaño del archivo. Cuando falta du, el índice Git aporta los bytes lógicos registrados de archivos seguidos para 391 rutas. Los tamaños anidados se solapan. Hay 1 tamaños sin lectura y 7 parciales.
- Se buscaron referencias literales en 15,566 archivos de tarea, handoff, informes y scripts de wave4 y en la coordinación, normalizando caso y separadores. El cruce adicional para los hallazgos de wave4 revisó 15,049 archivos. Hubo 2 archivos enumerados sin lectura. Se usaron también las coincidencias de un rastreo suplementario de otros textos. La ausencia se limita a referencias localizables por nombre o ruta escrita.

## Lista posmerge para main

El bloque usa el SHA completo del merge del PR de `integ/next-20`. Actualiza `origin/main`, comprueba el merge y muestra la lista que pasa los controles. Usar una sesión de main con metadatos Git escribibles. Ejecutar en Git Bash para las altas de Windows y en WSL para las nativas. Los bundles se pueden retirar en cualquiera de los dos. Antes de dar `APPLY=1`, confirmar que las rutas impresas siguen fuera de uso por sus dueños. El script comprueba los commits, el reflog y el estado local o la huella del bundle.

```bash
# Guardar este bloque como script y ejecutarlo después del merge de integ/next-20.
# NEXT20_MERGE_SHA=<SHA completo del merge del PR> bash inventario-limpieza.sh
# Añadir APPLY=1 a la misma invocación cuando main apruebe las rutas que imprime.
set -euo pipefail

case "$(uname -s)" in
  Linux) platform=wsl; root=/mnt/d/tmp ;;
  MINGW*|MSYS*) platform=win; root=/d/tmp ;;
  *) printf 'Usar WSL o Git Bash en Windows.\n' >&2; exit 1 ;;
esac
main="$root/strix-halo-engine-lab"
base=bf1224d3284f37f6bf133626d6cba8b245192d88
merge="${NEXT20_MERGE_SHA:-}"
apply="${APPLY:-0}"
g() { git -c safe.directory='*' --no-optional-locks --no-replace-objects "$@"; }
skip() { printf 'KEEP %s (%s)\n' "$1" "$2" >&2; }

[[ "$merge" =~ ^[0-9a-f]{40}$ && "$merge" != "$base" ]] || {
  printf 'Indica NEXT20_MERGE_SHA con el SHA completo del merge de integ/next-20.\n' >&2
  exit 1
}
g -C "$main" fetch --no-tags origin main
tip=$(g -C "$main" rev-parse --verify refs/remotes/origin/main)
if ! g -C "$main" merge-base --is-ancestor "$base" "$merge" ||
   ! g -C "$main" merge-base --is-ancestor "$merge" "$tip"; then
  printf 'El merge indicado debe descender de la base y estar en origin/main.\n' >&2
  exit 1
fi

declare -A merged_patches=() merged_trees=()
patches=$(g -C "$main" log --no-merges --no-ext-diff --no-textconv --no-renames \
  --full-index --binary --format=medium -p "$base..$tip" | g patch-id --stable)
while read -r patch _; do
  [[ -z "$patch" ]] || merged_patches["$patch"]=1
done <<< "$patches"
trees=$(g -C "$main" log --format=%T "$base..$tip")
while read -r tree; do
  [[ -z "$tree" ]] || merged_trees["$tree"]=1
done <<< "$trees"

covered() {
  local proof oid patch tree
  for proof; do
    IFS=: read -r oid patch tree <<< "$proof"
    if g -C "$main" merge-base --is-ancestor "$oid" "$tip" 2>/dev/null; then
      continue
    fi
    if [[ "$patch" != - && -n "${merged_patches[$patch]:-}" ]]; then
      continue
    fi
    if [[ "$tree" != - && -n "${merged_trees[$tree]:-}" ]]; then
      continue
    fi
    printf 'SHA sin prueba posmerge: %s\n' "$oid" >&2
    return 1
  done
}

hash_file() { sha256sum -- "$1" | cut -d' ' -f1; }

metadata_signature() (
  cd -- "$1" || exit 1
  local path dir
  for path in ORIG_HEAD FETCH_HEAD MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD REBASE_HEAD \
              AUTO_MERGE BISECT_HEAD BISECT_LOG MERGE_AUTOSTASH; do
    if [[ -f "$path" ]]; then
      printf '%s\t%s\n' "$(hash_file "$path")" "$path"
    fi
  done
  for dir in refs logs/refs; do
    if [[ -d "$dir" ]]; then
      find "$dir" \( -type f -o -type l \) -print | LC_ALL=C sort | while IFS= read -r path; do
        printf '%s\t%s\n' "$(hash_file "$path")" "$path"
      done || exit 1
    fi
  done
  return 0
)

drop_worktree() {
  local native="$1" rel="$2" gitdir="$3" common="$4" expected="$5" loghash="$6" expected_ref="$7" metahash="$8"
  local wt actual actual_common actual_head log state actual_ref state_hash
  shift 8
  [[ "$gitdir" == /* ]] || gitdir="$root/$gitdir"
  [[ "$common" == /* ]] || common="$root/$common"
  [[ "$native" == "$platform" ]] || { skip "$rel" "usar $native"; return 0; }
  wt="$root/$rel"
  if ! actual=$(g -C "$wt" rev-parse --absolute-git-dir) ||
     ! [[ "$actual" -ef "$gitdir" ]] ||
     ! actual_common=$(g -C "$wt" rev-parse --path-format=absolute --git-common-dir) ||
     ! [[ "$actual_common" -ef "$common" ]] ||
     ! actual_head=$(g -C "$wt" rev-parse --verify HEAD) ||
     [[ "$actual_head" != "$expected" ]]; then
    skip "$rel" "metadatos o HEAD cambiaron"; return 0
  fi
  actual_ref=$(g -C "$wt" symbolic-ref -q HEAD) || actual_ref=-
  if [[ "$actual_ref" != "$expected_ref" || -e "$actual/locked" ]]; then
    skip "$rel" "referencia cambiada o worktree bloqueado"; return 0
  fi
  log="$actual/logs/HEAD"
  if [[ "$loghash" == - ]]; then
    [[ ! -e "$log" ]] || { skip "$rel" "reflog nuevo"; return 0; }
  else
    [[ -f "$log" && "$(hash_file "$log")" == "$loghash" ]] ||
      { skip "$rel" "reflog cambiado"; return 0; }
  fi
  if [[ -e "$actual/rebase-apply" || -e "$actual/rebase-merge" || -e "$actual/sequencer" ]] ||
     ! state_hash=$(metadata_signature "$actual" | sha256sum | cut -d' ' -f1) || [[ "$state_hash" != "$metahash" ]]; then
    skip "$rel" "cambió el estado Git local"; return 0
  fi
  if ! state=$(g -C "$wt" -c core.filemode=false -c core.fsmonitor=false \
       status --porcelain=v1 --untracked-files=normal --ignored=matching --ignore-submodules=none) ||
     [[ -n "$state" ]]; then
    skip "$rel" "estado local presente o ilegible"; return 0
  fi
  covered "$@" || { skip "$rel" "commits pendientes"; return 0; }
  if [[ "$apply" == 1 ]]; then
    g --git-dir="$common" worktree remove -- "$wt" ||
      { skip "$rel" "Git rechazó la retirada"; return 0; }
  fi
  printf 'worktree %s %s\n' "$apply" "$wt"
}

drop_bundle() {
  local rel="$1" expected="$2" bundle
  shift 2
  bundle="$root/$rel"
  [[ -f "$bundle" && ! -L "$bundle" && "$(hash_file "$bundle")" == "$expected" ]] ||
    { skip "$rel" "bundle cambiado o ausente"; return 0; }
  covered "$@" || { skip "$rel" "commits pendientes"; return 0; }
  if [[ "$apply" == 1 ]]; then
    rm -- "$bundle" || { skip "$rel" "rm falló"; return 0; }
  fi
  printf 'bundle %s %s\n' "$apply" "$bundle"
}

drop_bundle cluster-opus-spec/wave4/merge/ernie_i-main.bundle 17971c4027c041a6f192e665896ade725a0c85fc4da5715f28d36157c765416b
drop_bundle cluster-opus-spec/wave4/next1112/fs_readme/fs-readme-final.bundle 113996e60c3550d0729b6e898b27be4ed9ca59348fea570383a8258c07d327ff
drop_bundle ih.bundle 155133dcdc7e2e342e347cf1ccfebad5e0312845cf5e747479f4aafeecc7d317
drop_bundle lint16.bundle 072ae3006b65c796f1f5533a7e291fc90386059f3b7f1c4ade3cc45c83a10050
drop_worktree wsl agyD-wt agyD-meta.git/worktrees/agyD-wt agyD-meta.git 2fa0f97986bd7640b6cb4c329425de60932a90bc 9f3e0380b5bf6dbceeb8b89e0e944ddde93d2d3fdb26080fad6d372352c60c15 - 75509a3f2a9a3613151dc3f3880eecce2f8bba6af67e90e35835f956823348dc
drop_worktree wsl agyE-wt merge-agyE.git/worktrees/agyE-wt merge-agyE.git 13784c3ae1048a654603d9365a6adf0c14497011 1559d55ca5ed06993f2ff46f32b395e413ffee0a6390e071e58c6756b8aad8d5 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree win audit-dev-wt strix-halo-engine-lab/.git/worktrees/audit-dev-wt strix-halo-engine-lab/.git d89f0b54368691c2dfc77d1cc9414393621f3e94 87333185ae4bcf70c6add2c243b26ad324caec561d67b33896105a42344143c4 - e820e6053b712c1156fd2921bffd0ff6455549ac2b543334d939879522c22187
drop_worktree wsl bas3a-wt bas3a-git/worktrees/bas3a-wt bas3a-git be3efaebab06cd38d6213e6a5507ea327e5cbc70 808336555f7dc13db75d629cc66106a2c5701f71966de5b94993a08228b1c501 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree wsl bas_gemma-wt bas_gemma-meta.git/worktrees/bas_gemma-wt bas_gemma-meta.git 396f2f4a60a79a2609289a931d8c341e1796700d 0ed2065b6806c9606432b31e5b11cdbfde8e67732dc18d3f0147d77f14257e08 - 75509a3f2a9a3613151dc3f3880eecce2f8bba6af67e90e35835f956823348dc
drop_worktree wsl bas_moe-dev-wt bas_moe-local.git/worktrees/bas_moe-dev-wt bas_moe-local.git 046714c3dbadced203d98f4bc04d6ab227554818 25e2bf1390876b74a5b6ad939aa3de4480d03bdb1de31b534a3331c5accdd733 - 75509a3f2a9a3613151dc3f3880eecce2f8bba6af67e90e35835f956823348dc
drop_worktree wsl bas_moe-wt bas_moe-local.git/worktrees/bas_moe-wt bas_moe-local.git 2fa0f97986bd7640b6cb4c329425de60932a90bc 413d6c60d87134f3ca1e5c918ec3f71214db013851370af144a47c8c50b2dd43 - 75509a3f2a9a3613151dc3f3880eecce2f8bba6af67e90e35835f956823348dc
drop_worktree wsl brfold0-wt brfold0-git/worktrees/brfold0-wt brfold0-git 9b57727f6ab77b153eb43ff81d4be7337a36ccc0 313640fb6135d8e7765b617643b031bc1cf45a46a8c542caf205c8c5456b8a08 - 9f2e9383c0eb670bc309f30d2907ddfdee52763bc8f3ccc3c172a48870e1eeef
drop_worktree wsl bx_pair2-dev bx_pair2.git/worktrees/bx_pair2-dev bx_pair2.git 8ec67a2f07c69bb9e4df7950e1161ce052c2b0d9 a24db0f8da4acf05fc8beb83e404d772f67e7ea08676717139215e73617811f5 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree wsl ciruchk-wt ciruchk-git/worktrees/ciruchk-wt ciruchk-git 70247f33f64469bb3f64e0402b61a7b37ffc56a1 ab461c502f1bd75704d6b7eccb1d41389a5c0f5ba21f04f1e5a01f3e8015fb7b - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree wsl dcx_spec-wt dcx_spec.git/worktrees/dcx_spec-wt dcx_spec.git 19155a6037477551c6b47f098f05aa646ec1b0f1 4fc564523bc3ff57f8bb12c0e98c7a18aaba397d7bfdb167a27095c1e54b3333 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree win dec_qf-wt strix-halo-engine-lab/.git/worktrees/dec_qf-wt strix-halo-engine-lab/.git 9aa885bd33b5a262b210f68ff4c92ca1180024b9 7d2e48b4de9b9b2756dc16d0dec43f6dbcce8313d984e241d9055ba98a34da95 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win dev14-kv4cuda-wt strix-halo-engine-lab/.git/worktrees/dev14-kv4cuda-wt strix-halo-engine-lab/.git a4cf7b9761bc9e4d534134cffcf4a891f43474c6 198bfcf91d4d45680923d26796d99ca930d65618bc6eb46b051480b2edee9820 - 0ebbe8840a4cda21ca3d66f03bc8a29a7fa80896f8518559e18a28fcf8005a0e
drop_worktree wsl drop_dsglm-sparse-wt drop_dsglm-transfer.git/worktrees/drop_dsglm-sparse-wt drop_dsglm-transfer.git 2608cc3d1b0fec50def101fa4208e5882a3632d2 f3854a86d8b522707bd79255745d2226c2c01c1b9e04d7f440cef5bc127f0e6d - 9f2e9383c0eb670bc309f30d2907ddfdee52763bc8f3ccc3c172a48870e1eeef
drop_worktree wsl drop_qflash-ready-wt drop_qflash-git/worktrees/drop_qflash-ready-wt drop_qflash-git 0dc006b9a6f07293ceca2c26571db6fdfdbc54c8 93c4c8abc4be48761979bf4c195a9b2e61b94715b652d2e9fff89e5eabf413a3 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree wsl drsweep-wt drsweep-git/worktrees/drsweep-wt drsweep-git f8bcfe66cdc6e2fff2347315241211f5bba9d99b a2682b652dedfc2854854c7901f67e73fea96fb03f589d4b4036a0edad42810b - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win ds-pfprof-wt strix-halo-engine-lab/.git/worktrees/ds-pfprof-wt strix-halo-engine-lab/.git 74817b28a278e0d3d0d0f548f8a780901bf14932 5b8c1f4d6e2a525fdef6bbcdc81ff5ac9ec8739b6ad5c16d338c7c0e8f16d408 - d2d76d64f528c907ede506130cfabc777af8700b0a30ac38e1f9e386a0da0688
drop_worktree wsl dx_fuse-wt dx_fuse_meta.git/worktrees/dx_fuse-wt dx_fuse_meta.git ba389661aad883cceff6dd6f2ac48efc55a27520 5444f08fceb20b8eb7ef377330656766a1800ed308f742c24a662457e847ddc7 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree wsl dx_kvread-wt dx_kvread-git/worktrees/dx_kvread-wt dx_kvread-git bb3b38a346bf2278d9e9c41d4e60aaced83cfd6c 21cba66d0b105c34e66030bd161a0f44f2dd164546202513c5a33a3841ddb917 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree wsl fewrow2-wt fewrow2-git/worktrees/fewrow2-wt fewrow2-git 2f5ba6a2d6f15f8b194e739a462be5ab300222c2 0d802b064e04ed0924990bbca92103dabf67a267dbb9eb3b03e30b98e650b7dc - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree win fix15-pair strix-halo-engine-lab/.git/worktrees/fix15-pair strix-halo-engine-lab/.git bfc66c472d1c5e31861672c9c36fc7ec98154903 252a752c0973de2c41d9046a3caa456d2ea66f394ef6eec9b9fcea4f8f2d5acf - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win fix15-qflash strix-halo-engine-lab/.git/worktrees/fix15-qflash strix-halo-engine-lab/.git bfc66c472d1c5e31861672c9c36fc7ec98154903 123ab74a602a3eb4162aacf3165e27d776107daeca76278e19f109d6cf8519f7 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win fix15-wt strix-halo-engine-lab/.git/worktrees/fix15-wt strix-halo-engine-lab/.git bfc66c472d1c5e31861672c9c36fc7ec98154903 96c87477356305ef1f237475c85042268b7d87bc83e98310e048edaebe7f3558 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree wsl fx_cuda-wt fx_cuda-git/worktrees/fx_cuda-wt fx_cuda-git 727bb02ae5694b4c3f20bb9061806b886fe36f13 864864589c0a6cc6c60c79020241ca68699b156e564c5536e706ce41abf2eb52 - ba0c26cfbfde7f3f9d095c75a2162734eb0e6a82ae5339e5bc91618c76564b9a
drop_worktree wsl g_o143-wt g_o143-local/worktrees/g_o143-wt g_o143-local 307de1dce852044f63113ec21891e7e35c7a6355 4110b8aa23a13b1695202af48a3e7aad51ce852e2f9035dc0952d6fe7c06706b - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree wsl g_o320-host-wt g_o320-git/worktrees/g_o320-host-wt g_o320-git b353be21e6d648a10bb6aa7b24c3a975bcd60aa6 5f3212915c3db128027bc1fcb30e214faf3120a28d065945f9cd22ac821cbb2e - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree win gaps-wt strix-halo-engine-lab/.git/worktrees/gaps-wt strix-halo-engine-lab/.git 7ea3aae68fd720cd6433f0eef98633128159fe81 806ef3cd80516e771c1bedfea84eabd140d25f5de36d68323a869f89af083135 refs/heads/gaps/one 0b6757f5b6229410da2f9901ad7fcbc68429b84e07f9802b24d5c8741f3878f6
drop_worktree win gate11-wt strix-halo-engine-lab/.git/worktrees/gate11-wt strix-halo-engine-lab/.git bfc66c472d1c5e31861672c9c36fc7ec98154903 ec291aae7e689916a7b8bb7f33c73198bc2890f958c74cf1cabc4cfce0544bd4 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win glm_dec-wt strix-halo-engine-lab/.git/worktrees/glm_dec-wt strix-halo-engine-lab/.git a069b7a8ecf5002145dffb0a99aa13426feef090 5ae8e848ee0119c4a7fb7c54b319b280e0b4d42db72328e1e734e8dfb14b5765 - 95d7267be910ad003512d742e5552c9af0919069c41e6674a68a87aba9bec29d
drop_worktree wsl glmpf-wt glmpf-host.git/worktrees/glmpf-wt glmpf-host.git 8ec67a2f07c69bb9e4df7950e1161ce052c2b0d9 efc23fcfcfc70f13850e5a5d36c3ec68b084b923e9549c2a76936d58a635a703 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree wsl gpudirect-wt gpudirect-git.i7k1zf/worktrees/gpudirect-wt gpudirect-git.i7k1zf 69b8bb8a6de4952b6db05e4089e5290571b2c19b d8a89cdd09c1eda784f86c08d9a5853b90fe8cb8d3993318aa71bf884e90ed1e - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree win hot-dual-wt strix-halo-engine-lab/.git/worktrees/hot-dual-wt strix-halo-engine-lab/.git f16ebd843d28015d92947a0de91af727b91919bc 252624a8639ca055eaa747e52f4f04a819265f7b761d7951981f00999c26b6c1 - 47406d011c458715d7854725ec2abe8c363d217519d3727840dde04d83fcfb31
drop_worktree win hy4_gap-wt strix-halo-engine-lab/.git/worktrees/hy4_gap-wt strix-halo-engine-lab/.git 63d752a3121fa243676c578d64baf6feedbff753 d9e21cf207e8d9ec04ad92a4edabfac6b185ae9b84e89f23d3d74f893dcbb126 - fcf2c17a5517a787beb2d4d7fbf154b39e6f5745edabbb39a4d05dfa8e4ae662
drop_worktree win hy4pf-wt strix-halo-engine-lab/.git/worktrees/hy4pf-wt strix-halo-engine-lab/.git ebeccbb518e9f8991458183dedb8df8428b62cba 367705f4a3b938f7e05e44cf489d3d18f409694adec6ea990c4d37e351fc896c - f14163e70cbcb2fc2f8723523e5532e36f293169337facbf11408ba0aa276ef4
drop_worktree win i14c-b3 strix-halo-engine-lab/.git/worktrees/i14c-b3 strix-halo-engine-lab/.git 04cf3b3c2354a1a86e2ba840301a4cbc3552b36c 47c6e2fad9a48f4c6dac3017584c63d3252adaf72046573d40cb78c87d484ecb - b3a8a2fed44b6bc7fc249d7a5b0abc132cbaea10afd2f301edc7fe33f839aacf
drop_worktree win i14c-bas2a-wt strix-halo-engine-lab/.git/worktrees/i14c-bas2a-wt strix-halo-engine-lab/.git ab5b7e460cb88f9a170df667bed1ac5e3f9da993 6559019b065d063fff4ddf347c2ab4cb7fe21654eb76c47adfab476449966360 - c6210c668fc99126b3ab589c5c581b3991b93a505bc1dcda01a8766f042716de
drop_worktree win i14c-nvfp4 strix-halo-engine-lab/.git/worktrees/i14c-nvfp4 strix-halo-engine-lab/.git 15ee98b587aebd5ceec89bd0558bc4bd6c6efce1 2891f09370294e3b5c87360ab6702c7c65caef6fd05636582e47f9f22335ef87 - 2f0517a4acaca00e8412f95597312589ad2736da417ec6e0c0f56bafaf0b3e20
drop_worktree win i14c-qflash strix-halo-engine-lab/.git/worktrees/i14c-qflash strix-halo-engine-lab/.git a7418711e365277ef13219f565d67d80e6b62696 19f8e3ac5df79293fe5a3deeb341214775d9fc497e62283ac8a6c5efac9767c7 - 741587dd006ef31230735cedb650da6d6d20ff50ce121611da925c1f1ee685ee
drop_worktree win ink-hip-wt strix-halo-engine-lab/.git/worktrees/ink-hip-wt strix-halo-engine-lab/.git a5d1398dd9e32b17248548565a5903651f2689bf 156ac0afab57fea22e04aed3a1362cc48a8db15f47bbd36f8430dea13760a432 - 75509a3f2a9a3613151dc3f3880eecce2f8bba6af67e90e35835f956823348dc
drop_worktree win ink_gate-wt strix-halo-engine-lab/.git/worktrees/ink_gate-wt strix-halo-engine-lab/.git 49fc19261e446903536952c3da94987b84713daf 34f0ddd448e1ac327d96c96374e7ead4718f5356142c9653f29f26b0d0efa388 - 2a974d4a958d413ed8863b074ccd52a971c52a0fef95eef2f7b53518e01d398e
drop_worktree win ink_spec-wt strix-halo-engine-lab/.git/worktrees/ink_spec-wt strix-halo-engine-lab/.git 6aa6746d09fb7ed5c74152009f87fe08afaddabe 7557fff55bb5380dc75cdb0dfacd40278207b5fc52442344194956d81180520b - 95d7267be910ad003512d742e5552c9af0919069c41e6674a68a87aba9bec29d
drop_worktree win inks-attnprep-wt strix-halo-engine-lab/.git/worktrees/inks-attnprep-wt strix-halo-engine-lab/.git 00bc24399945592aba4b91cd8e910187314e6783 b97a3cbcfce4102375ec9ff8ac971cdf3823b8083378969d5a8f34810401e10e - afdb0eb8612a5483c21aa971e0ecd7454ed5893deb6f05b38f2042d94ada670f
drop_worktree win inks-prof-wt strix-halo-engine-lab/.git/worktrees/inks-prof-wt strix-halo-engine-lab/.git 00bc24399945592aba4b91cd8e910187314e6783 f5ab4fa852a1aca142aa4c551a5def3e3369cd4c8a41bdecbc4abf3eaed81fac - afdb0eb8612a5483c21aa971e0ecd7454ed5893deb6f05b38f2042d94ada670f
drop_worktree win inks-router-wt strix-halo-engine-lab/.git/worktrees/inks-router-wt strix-halo-engine-lab/.git 00bc24399945592aba4b91cd8e910187314e6783 33b70f5dadc692a9c1ceb03547c4fcd75bb112cb455996078f8016c9a8aa697a - afdb0eb8612a5483c21aa971e0ecd7454ed5893deb6f05b38f2042d94ada670f
drop_worktree win integ14b-base strix-halo-engine-lab/.git/worktrees/integ14b-base strix-halo-engine-lab/.git 2fa0f97986bd7640b6cb4c329425de60932a90bc 542f82d8edfe4cd977b7288b2e3f33f088da29de3ef1cebfc1b64d50693fbea2 - 75509a3f2a9a3613151dc3f3880eecce2f8bba6af67e90e35835f956823348dc
drop_worktree win integ15-wt strix-halo-engine-lab/.git/worktrees/integ15-wt strix-halo-engine-lab/.git d1c0c72feaf6fd01bd1b3bd768906ad61bf0d0f7 f19b9320d05d85ebaff31e5d1665a241bc8b4dab794764749fb40d173b8ab232 - b60285cc207ce83dcd3b06878ed5369a162dfa797954cc466d4bbae06877844a
drop_worktree win integ16-p-calib strix-halo-engine-lab/.git/worktrees/integ16-p-calib strix-halo-engine-lab/.git 211465988923acb6dce7cb1e4dc46de449db93c9 ae75ea54e353bee81e27561b40c5c1e47245277e106c195a064433682d7323fc - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win integ16-p-drds2 strix-halo-engine-lab/.git/worktrees/integ16-p-drds2 strix-halo-engine-lab/.git 8d1bb35647dd76d240dc457e23425bb51d42f11e 10bffd0320305a0ed4428fc13ba1e23cb5e5db7ce5292924c418b790022c8f97 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win integ16-p-hy4iu4 strix-halo-engine-lab/.git/worktrees/integ16-p-hy4iu4 strix-halo-engine-lab/.git a4701032b49078ecfaaf878f3ef168eb157b417d 35f174af0cb8584074efbce24c806f604fedf08a8ba8aa700f73d10853ea691c - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win integ16-p-mmslab strix-halo-engine-lab/.git/worktrees/integ16-p-mmslab strix-halo-engine-lab/.git 2dde16ebdf086bad414292121cf5255b628ad96f 3de22c74be63dab0cc438f37940d2c38cd3e7b88ab22fd6f92f867f9cbb0999e - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win integ16-p-qslots strix-halo-engine-lab/.git/worktrees/integ16-p-qslots strix-halo-engine-lab/.git 39438ad1f940096113445767a6b70fb4bdb3991c 728f270f4f7dd43298439f1e1d1972e9620ca4112986f9fad642d5f9dc0c0857 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win integ17-p-bxernie strix-halo-engine-lab/.git/worktrees/integ17-p-bxernie strix-halo-engine-lab/.git 5eb7e2471da345dc43321850acd45fe5c82c1a19 46305c2da8fe7d8cdc42d5938e2b5d5e5a5dd0c215d3fc00cc15d104ddf4ac2b - 43e3a7e4244184d86fa1b773675a4efdaba6450fd0b66e78d00d7fd71f08669a
drop_worktree win kv4cuda-wt strix-halo-engine-lab/.git/worktrees/kv4cuda-wt strix-halo-engine-lab/.git a4cf7b9761bc9e4d534134cffcf4a891f43474c6 20266ed215613f2ddf59ffe0cf1d0e3d5e5cf32275e252010c018067b6bcac27 - e820e6053b712c1156fd2921bffd0ff6455549ac2b543334d939879522c22187
drop_worktree wsl lint16-wt lint16-store/worktrees/lint16-wt lint16-store a3451237a5ffcf377097857da0459be2c731273d 6e368c881e533b6863c53c43f74f274e23d025e255545aa2f97d41ad065e77b6 - a16afe4ed0adb2152eb69545a19fe30bcaea40ea7a2748a77816a02b0dead391
drop_worktree wsl lv_ink-wt lv_ink-git/worktrees/lv_ink-wt lv_ink-git 357e816d569cf99e82c53cddead238f7abc5ca3f 4f669d502e56143f88a15b54deb61551e8628459323ee5712b599b730a6083fb - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree wsl lv_nemo-dev-wt lv_nemo-local.git/worktrees/lv_nemo-dev-wt lv_nemo-local.git 1190ecd6ca97bfc05bf56228cc8c6891dbc4ed34 191d6b6b0052c8f18f2d3675909102086e31068bc0b04777176fe979175289f0 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree wsl lv_pair-fix-wt lv_pair-meta.git/worktrees/lv_pair-fix-wt lv_pair-meta.git 291db9475b5545fbed28511dae99ccd8c839ab35 3faef5d827cdf6d3215c9fede91460e6cb987939530ee39ada992e9dea2d2feb - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree wsl lv_qf-wt lv_qf-local.git/worktrees/lv_qf-wt lv_qf-local.git 36a9981a0f08e4ec8816ec0041ebc3242f0c482c 0093f829bac99dfeebbf482db462872eadfa96b2787559549b0fe2811aaa5bf1 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree wsl lvsweep-wt lvsweep-git/worktrees/lvsweep-wt lvsweep-git bfc66c472d1c5e31861672c9c36fc7ec98154903 7dceb7eddc8b7ef11f5343184dfd14296b32672c2a30462b748a12a5250c5051 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win meas_rtx-wt strix-halo-engine-lab/.git/worktrees/meas_rtx-wt strix-halo-engine-lab/.git ca2de6ae8393a89b2ca879d2687f6eddd31de0f1 0437cd79e07b986a1321cd9522eab3e48b66fbce5a5f0a739bce3294e7d2605c - 490b0a208355e0f839274ca15a891cc3a96e87b3ec95732aa4fbdfeab7cdc8db
drop_worktree wsl merge-agyE-wt merge-agyE.git/worktrees/merge-agyE-wt merge-agyE.git 2fa0f97986bd7640b6cb4c329425de60932a90bc 4afc1eb1c569640a634ba1da21d8b50711030827d8d35aaa2a167dbf9ed41158 - 75509a3f2a9a3613151dc3f3880eecce2f8bba6af67e90e35835f956823348dc
drop_worktree wsl mia_hw-wt mia_hw-git/worktrees/mia_hw-wt mia_hw-git fa0b42672d7408e5398a3fbef50d93bd0d985915 1153c8383c64ed3e40dfb7107570205938aa63504f07190dc5f5b53c33cd09c6 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree wsl mia_sw-wt mia_sw-transfer.git/worktrees/mia_sw-wt mia_sw-transfer.git b2a5705214bd1d6708b49f94bebe4272954f5f89 609e5edb8e47f613957cf7b24c534086b7e8d76b84c8b5b6bf6be937ec523ccb - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree win mm-cuda-M7 strix-halo-engine-lab/.git/worktrees/mm-cuda-M7 strix-halo-engine-lab/.git 7ea3aae68fd720cd6433f0eef98633128159fe81 f0bf5df34c30872d6ae8a04b489c27f6198d48c3e18de57808e9df651afb51b4 - 0b6757f5b6229410da2f9901ad7fcbc68429b84e07f9802b24d5c8741f3878f6
drop_worktree wsl mr_qflash-wt mr_qflash-git/worktrees/mr_qflash-wt mr_qflash-git 1fce665d70b5576879f83766040ff78d959ac6bc 4d75f036d6480bf1f2048afee96dad4730581ca8dfdbdecfec6a26a11fe56dac - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217
drop_worktree wsl packbits-wt packbits-git-cache/worktrees/packbits-wt packbits-git-cache d56b684c6f13ff7f39ff7d63efbdd93e94390991 d4160eae4c9938df5689db6cd715309264d491af477c4b41eb6410f8a971aae2 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree win pair-multi-wt strix-halo-engine-lab/.git/worktrees/pair-multi-wt strix-halo-engine-lab/.git 6673ae9738cc1c7becf8920841b3e01b5ce7e0cf c49ff99255fc30e2b3bd8810ac13105b8beb0d286a9051296526914e2368bad2 - f14163e70cbcb2fc2f8723523e5532e36f293169337facbf11408ba0aa276ef4
drop_worktree win pair_rtx-wt strix-halo-engine-lab/.git/worktrees/pair_rtx-wt strix-halo-engine-lab/.git ea7f0431abaeb5cef12e6872374321935bf2270e 8ee46cef987a97a5af3397bed0669d2de2184587c8911cc2dbd1ff5a842ec0d7 - fcf2c17a5517a787beb2d4d7fbf154b39e6f5745edabbb39a4d05dfa8e4ae662
drop_worktree win qf-beat-wt strix-halo-engine-lab/.git/worktrees/qf-beat-wt strix-halo-engine-lab/.git 0ab729bc57a8d6fcb9a8bf8eca267282c84d68ed f70a6eac82e6145104c4eb7032aa38824e9cfecded4319c229a8f1b4380f12d9 - 2f0517a4acaca00e8412f95597312589ad2736da417ec6e0c0f56bafaf0b3e20
drop_worktree win qf-beat2-gdn-wt strix-halo-engine-lab/.git/worktrees/qf-beat2-gdn-wt strix-halo-engine-lab/.git 99c12d5b67c12914d22cd396fd26909846e66b8f ec9b9f4196ee30d0e6c7eead9059fb9e3731551f609284c718eb04e439eaa0de - 50555867f2c701309d81edd69f1b9d653b18714fa9d36cda92d4c059b537defb
drop_worktree win qf-beat2-wt strix-halo-engine-lab/.git/worktrees/qf-beat2-wt strix-halo-engine-lab/.git 062a9c976f40057d2dd9b01a4ed08daf5e8a18bb dd9764292e3ac0557094f369200ee06dd19b266db9edcaeb0a245c44e6b3f0b8 - 0622d681583e5ac0096b6f52969de93df95b74010d33f2025692485ce2b8ad4a
drop_worktree win qf_clipf-wt strix-halo-engine-lab/.git/worktrees/qf_clipf-wt strix-halo-engine-lab/.git d0823a58d4a9132211941fb4be946e119dac5064 8339e438e6902b178a068147d3b02484375ae16db111430e675891bc0f89f585 - e820e6053b712c1156fd2921bffd0ff6455549ac2b543334d939879522c22187
drop_worktree wsl qpipe-wt qpipe-git.9G77Te/worktrees/qpipe-wt qpipe-git.9G77Te 9fbb5f698a28b3656b6399b4a6ba532c3bb4b440 20b06895bb31d70a795bcc50881231b3ef1a776ce84964476869ae03ab4753b4 - fcf2c17a5517a787beb2d4d7fbf154b39e6f5745edabbb39a4d05dfa8e4ae662
drop_worktree win rec-guard-bor-wt strix-halo-engine-lab/.git/worktrees/rec-guard-bor-wt strix-halo-engine-lab/.git 8ad9c40c494de2193379ac459b0bdae560bc251d 41020246cd7e8a5ac5a8939cf7b4055ec9a9fc2ae07823dfd4ccaf1f76612876 - 25eb21899143b4fb27c8071f9ea08c64f7b92b931070da4506c284cb6c7d461a
drop_worktree wsl retire_a-wt retire_a-git/worktrees/retire_a-wt retire_a-git 50bf6c0cf39afa02b68a0f52ed102efcc594a310 b1a2bd4b31f5bd71d73c00f8a146ea1735d402baf724aad458c4b6b67522b627 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree win rg-cuda-7067c20 strix-halo-engine-lab/.git/worktrees/rg-cuda-7067c20 strix-halo-engine-lab/.git 7067c2046f4f9e32a3e7dc8113f0369de2ebddb0 27109e432fed0747d439c9d3231d5f89426f8cb4e63ab0d01e2a72b8f90f4bd2 - 552c9bc4f4593914915e7d656452368d77ab8981412bbcd8778ae051ed2bf7d5
drop_worktree wsl rg-hipslots-wt rg-hipslots.git/worktrees/rg-hipslots-wt rg-hipslots.git 1fce665d70b5576879f83766040ff78d959ac6bc 2ec028eac3576b42716dd0ccb391e6ffb0ff70e51c856673111b45543969bd09 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree wsl rg-residency-impl rg-residency-meta/worktrees/rg-residency-impl rg-residency-meta 1fce665d70b5576879f83766040ff78d959ac6bc beb868bc6a73610f7c34892fe19034e41395183ad05d06a5b476954c6daccc89 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
drop_worktree wsl rg_draftrunner-wt rg_draftrunner-meta/worktrees/rg_draftrunner-wt rg_draftrunner-meta 1fce665d70b5576879f83766040ff78d959ac6bc 37710141f040506e7b1e032fce8f45808fae122609750f0dfdf099f1757cb8c3 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217
drop_worktree wsl rg_inkkv-wt rg_inkkv-git/worktrees/rg_inkkv-wt rg_inkkv-git 1fce665d70b5576879f83766040ff78d959ac6bc b69fc235afbc5777beed4d96409d3990d5e05180cdc4fea08392497bcc485bce - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217
drop_worktree wsl rg_r1union-wt rg_r1union-git/worktrees/rg_r1union-wt rg_r1union-git 1fce665d70b5576879f83766040ff78d959ac6bc 3f12746268dc814deaa819134fd9c25cc3d3b5e9f6132543fe7520f57d3e4394 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217
drop_worktree wsl rival_gap-wt rival_gap-git/worktrees/rival_gap-wt rival_gap-git abbdbba006991f0768f6a2bfb187a162b0651829 955293d27832adecfa5782969384145cc33a8221dee8ed176e81d8d84f0c4a2e - f14163e70cbcb2fc2f8723523e5532e36f293169337facbf11408ba0aa276ef4
drop_worktree win rtx15-wt strix-halo-engine-lab/.git/worktrees/rtx15-wt strix-halo-engine-lab/.git bde054f4735b4781760f448a0b22aada97b8fae2 c671e7bf8910ceef9ce1eec37269f8faf3f1953679084fa52a81c5f920dc58fc - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree win rtx15b-tma strix-halo-engine-lab/.git/worktrees/rtx15b-tma strix-halo-engine-lab/.git 2b030fbcc9a3d597f15f4c5e47d7c64bc74dcac0 d73b4c484aa8fdd356cf769a3fd7f732dd61db426354b6e8d4982e601513af84 - a0ff9b97e0a23c301b8ff90ac5dd43b43a7e91de53c002d1b57ac3035e4ff5d6
drop_worktree win scale4-wt strix-halo-engine-lab/.git/worktrees/scale4-wt strix-halo-engine-lab/.git 7ef662d2a87165bac0f2cd461dc519a6bc0ea9e3 d72de06cb3c59922f0a1fe8a8161232038fbc22d28dee1aa6a60cc54d0bd45c6 - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree win scl-bind-base-wt strix-halo-engine-lab/.git/worktrees/scl-bind-base-wt strix-halo-engine-lab/.git f9dd18d784c8a6215d7b2c6907692070ac94bf32 5ae28d315acc3b23e60eb02ecdff5356b173e7bf2944ddf99a636f969850036d - ba37de8e6a4a73706bf407fc5e62da44be48d2abb7f57b9c1a2b560b7984746d
drop_worktree win scl-bind-wt strix-halo-engine-lab/.git/worktrees/scl-bind-wt strix-halo-engine-lab/.git 45036c26f7f653b4252fd8482ae164cb5783e804 57f191b45662b7b98a3998c8ac0b0f9a880988437971f1070632913b92670d85 - ba37de8e6a4a73706bf407fc5e62da44be48d2abb7f57b9c1a2b560b7984746d
drop_worktree win spill-fix-wt strix-halo-engine-lab/.git/worktrees/spill-fix-wt strix-halo-engine-lab/.git 11311127428de5d615c020fdf7e2818d89c758b3 4734fc979e000e995f3490e28804c82e0f842deaeec3d0cf0202b916f3de974c - bebbc9a59b2ff03faeb55f80900968932c9e8984db187a085c307b10c36b6224
drop_worktree wsl srvcli-host-wt srvcli-git.hYR8lJ/worktrees/srvcli-host-wt srvcli-git.hYR8lJ 8ec67a2f07c69bb9e4df7950e1161ce052c2b0d9 580768ac18c240a7d44ac8d8660d16c42bddd2c46343d869a3ed729dda1120dd - f2d4b450da20723c0bfaf27f49b509e76b43892dade5682a92d3b0649b4cfb03
drop_worktree win tm-glm_rtx2-base strix-halo-engine-lab/.git/worktrees/tm-glm_rtx2-base strix-halo-engine-lab/.git 61c25610c06dc7164782c17b811b65263458ab75 b93da2d660e5cfc6d9f4901c301def20b89a399773f497a0b2370354d4d17da8 - 6745267ac7cd940230d3f43bd2d98475b44614711912a868dd133d00700408d8
drop_worktree wsl tmafix-wt tmafix-local.git/worktrees/tmafix-wt tmafix-local.git 09f083530d3997babae86d91f8530b4d2ae71dd8 aee8667eaa553f147f73d476917c799e0396fc442422652f4681d419e349a084 - b5aff1669d5a2fa53a09423f8c0e178c3e632eccb0bee452c1c2c6b5bb605022
drop_worktree wsl vllm_pair-wt vllm_pair-git/worktrees/vllm_pair-wt vllm_pair-git d4cceb3c4f4bb4e7a31ecf967dfa3bec9ebf8d6c bd688a3936b44b231a0ce4f357eabb5bae51a00705d8d7c7b44b8536fab12da3 - 75509a3f2a9a3613151dc3f3880eecce2f8bba6af67e90e35835f956823348dc
drop_worktree win ernie-tp3-wt strix-halo-engine-lab/.git/worktrees/ernie-tp3-wt strix-halo-engine-lab/.git 2be7297c3a190e928bbbfb12f17d1ba764d7dd25 15ee1fc3f03917920514dadf626cc8b7b5f597de7b2cfc7621739c8483e380f3 - 2a974d4a958d413ed8863b074ccd52a971c52a0fef95eef2f7b53518e01d398e 2be7297c3a190e928bbbfb12f17d1ba764d7dd25:7a9a9566a4cce4ae8ec0ac0b8c95ff644ae148a7:63c8f33e204cb793c111ecefb3cefb05c2079ac8 b584d8181c7ed9851b729aa7a90ba33ff786444a:06a29099248b82f1a1a9f537ee353d44d0dfc0f8:b0ef8418c8d4d9e66ee5d450be46a4b25bfcae8f dfdbc0c575698542c87daa203ec7676f0b09dd49:21df484a582eb7e4bdff61f99863c1279e446e01:667247b7c7b82fcef4c0260d04ad1121b2193b01 c8a7934f116fbe9a1982e621d668ba22ac93ca32:b07aa2810f2802c7a8bf442feed44d9d9c352de6:8c4e4e69f466d0f3a9e72880bfe6b78a3b4681b4
drop_worktree wsl fx_cuda-fix-wt fx_cuda-git/worktrees/fx_cuda-fix-wt fx_cuda-git f7036890e781a5c5b491d3b578a6ed536ceb8b16 1311bd4bda0d2165ae08d07416b009219ee7dd1ddb6847c82ae8a63ef0bf6afc - ba0c26cfbfde7f3f9d095c75a2162734eb0e6a82ae5339e5bc91618c76564b9a f7036890e781a5c5b491d3b578a6ed536ceb8b16:feff7199784d0dc0bc9c3c19ea2ca95c42b81ad9:6fb5cf9209278da09bca5936c1df6536794e2986
drop_worktree wsl fx_pfint-wt fx_pfint-git/worktrees/fx_pfint-wt fx_pfint-git ad538b894c6414ef13778989cfb503045c62bc08 42f6e2394f175c064fcb164aefd01e872bee0d1dbc668ce39d77b06810485b36 - ba0c26cfbfde7f3f9d095c75a2162734eb0e6a82ae5339e5bc91618c76564b9a ad538b894c6414ef13778989cfb503045c62bc08:f6dbe9970f4f3a6409e4fb43975f3a241062710d:cfd8ad828e613617d86c4de395e66a80400ef482 f16ad614e88d4c58d5f6d1aa6b1abe300d30bd0b:c2eb03fd97dc180c959efa65b72e7af7f17b3481:ce53bef3200ef810ff23f8ea93c8df4660704be8 fa9eaf125bd0099c3e9a274f5adf2d9ec05d1328:5bb849a2f6e42e4a49142d10bcd1c4f89669e7b9:35c1410ed396292c94dccadf1f11db603dd0dd9d f01be5d5d57a3ebceefe2f5b3f19e19954266cd1:0f955cb2bb99d124ab7f691044343910d2d2caf5:474b0e14e5a2f91660b37712827c87c2c1d3d3ad 2533ab2fce734896c43af0360447e00461a2c432:6082224dd56b4db951b5cb9db4fdf6aaa927488a:4ae3f226f4c03bddd24d65d66902f8113c4fca44 dc847a17c91de94273f204f8e9355b1770442c9e:ef312c0e9a2edae2b92062c2b90f6e10aa5a5f97:a2657874692f4471cfe0d0a70c9243a56bd9907e a74e5dac1d6fded354136c1a32a2b5de87ae61fe:f66ec58b8c67161ea7c2ab3279dd222bb19d9a11:cb8afbbb248489c7988136a4ba00db878a761902 67ec657af56c5fe6289474eecc3f2fdd7830fa50:4dff0f4d8feea32cde16d37391a3ad6cd4cbfa08:bc3067ebd436b1369daf68a66818a0ca70874a5f c7ef1e98921be1b59eba5d6047cca2814a389814:b85607a451392768cf4529941134a928f6b82fb3:76e78fb3dcc2de5fef6ee39b67d057277c92eae5 cd07a77884e6bc3df182e96f239176c3d3929801:d6c305608ebcc12963ec76fbfa31a88f0f281c4a:6c32656e649724e1398207c9c0ff403fc600bc7b bf3f482f5e6c3611209afe8efed72976ffd45feb:597b50e695eae80366800f66ee3a696168fb38ff:43aa9958ad6452ae107888b0c7c9da6bec577e87 a8e5a57a1d01bc3d0f7b8dd41970b8f093a97749:df5c661e98b0c7615a0a180b9a78895bfe61fdaf:603d5d752a295324da234f984dd951cb54608fa4 64c30071f1fce32c1b08ea19950a2235cede0e27:0c8e0b97e64683c7c6c3d8d91529e083a76a1370:d42db7a84c5b705b11f8c0ac677b239dcfc361cb 388abea4df013ae56af25291d1f09cc6aced6dd6:e79242d5e8781281c9f5679eda8da9fc78cc5271:42286653d1b3d61f81f1dbe5b1fc048984c2ef59 6901600b8156afa04b589e0eaaf400509355d321:950fcf667a1b0c6fac28be2ec32dc20aef9fe389:56db7d79e4d8b0f11fd93da716c85c67884e79e5 cd23bed87e77884294d7248a8bf0ff5660ba97f6:0501275edef9266df53ec524b9eda8d3a0de9ff3:43dc2897bc06b5162bb84f8814e43665a0562230 91656a742dda11dd38fc66bb4f3dfe29b9fbdd97:dbaf32c0201257e407b45c04acda025f417ff90c:018a2ca46b1a24eb29fd35b7a47809e4f41df051 7dba967f30b3db2473123326a6cd2f3f15db8eb2:0b148a4e2e044f1040a23a743a918f3f0b08a875:f3b150d0514a6e58462aaa67d442a0a55b3e090a 5c3c7c2f705978340e33cda9701c22456cef4353:9581063ca29ec4af4995def3a57688ec004b4109:f93002dd30888034f1140071e1ce267ae68b0d42 20b6202613b54a18d7e7996a9ae4ffc639294d49:32e5a44c3b74035afccf33f57e13a5ffab777fe7:b18108a67e957d75a04a7dc98bd75af624743d16 c3e05c0f745d130ac71ebfa55bde0f788daab83b:a1714fa1836474b0617a63df50d0b99dd5a200f3:ec800cd3a0e585d21a08cc8b891d5ae4b48c8cdb
drop_worktree wsl mr_glm-worktree mr_glm-git/worktrees/mr_glm-worktree mr_glm-git 19c0ad287806e517bb6df6256c4fd7015d6bdbbb 15d8eb25d4f10a2727f561f72057926fb4cb16117a06e8095697c94fae794e4b - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 40e453169924264f91ce9feed2e369f6fc5b48c4:4dc432307a59117baf1d9d5cd528b61dfebb6c02:52f3b2bb8dbdaa31499a69f6cea7bfc39886ea0c 19c0ad287806e517bb6df6256c4fd7015d6bdbbb:c83010a1ea834f5e3b4463ac1ae4a7638687c02d:6ef3a9b5f54a5f7eae41890f1c757fe0f25c39ee
drop_worktree wsl mr_ink-wt mr_ink-git/worktrees/mr_ink-wt mr_ink-git 9c4bd52c79826ceebea9954505f4b58b8569885a 5b41d854cd1f7aebdac2d074ddfb3443810d9205d8cd6064af7a8b8eefbe7eae - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 9c4bd52c79826ceebea9954505f4b58b8569885a:fc0c541373dd571ee33f9a7e8d596193ff96ae97:bc6790682bef045bad4fc8f78b93b52856cfdaec 654e6f22db0b6924afbb1b570d5090825233d60d:25b753ff6af85ed38298d1e92f8edbf651a0b6c8:37e933b48021e690b7821bf30375aa1d9e0e51e9
drop_worktree wsl mr_qflash-direct-wt mr_qflash-git/worktrees/mr_qflash-direct-wt mr_qflash-git 0e55ce89fbf9ef4e58b20d66129aa58ae613c2cb 68b2161d6cfc2902c184b0afff1a9c385267338d0cf25f88479e0accf7fcd829 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 0e55ce89fbf9ef4e58b20d66129aa58ae613c2cb:480203824379f2b5cc14b2d5d3032b79f4f38b6c:3fdf15afa6546454bf0847eb2f364ad0f6667a91 37c836fbd8206dd9904306771694632181d0183a:eea4987920595d597ad8d22e53819337ae785aca:f2af67ded533b4650b84feeea200949e75062ae4
drop_worktree wsl readme_cur-docs readme_cur-git/worktrees/readme_cur-docs readme_cur-git 4311580fac7278717599f7d583c102eb27efa509 7acca6ad196e5b8bb6465e39b6634883764fe1c52b81727e3b7e01ad54dc5b3f - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 4311580fac7278717599f7d583c102eb27efa509:48db2baccee970e54b7425d3ee49def23e3f9bf8:72c83db2a43c206cbd047786df0003dbf17663d5
drop_worktree wsl rg-conformance-wt rg-conformance-meta/worktrees/rg-conformance-wt rg-conformance-meta 8aa1470dd13b7dde54d2f70c188c6a71fd639dc1 e26dfe173acd237a4cea293edd891563aaa375886e905318f9ab87cae5c49a97 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 8aa1470dd13b7dde54d2f70c188c6a71fd639dc1:929933d90660a3a58c6ab84e1f1c65f46b579086:491505e4e423322938daac5160bb8168a3dcec32
drop_worktree wsl rg-hipslots-delivery rg-hipslots.git/worktrees/rg-hipslots-delivery rg-hipslots.git d70616a8cc7e19728950f8455d7f2a60c0c498a4 cbf65fc24e8412841654088e6c92923966166967fe8aba4ae56dcec91686c1a0 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 d70616a8cc7e19728950f8455d7f2a60c0c498a4:05750e0dc278307eb3dfbee7b8dbf5ea25423056:7b15325d08c146a0d5ba9a5699e0e4c5d17a662b cd4331bf1267c43e02d85f299ace16639ce586c2:e2f161411ea8d5a68fb515299d329fd001bf3a68:b504f9b10d7cfca96afc47eb75f22b39364ec35e
drop_worktree wsl rg-widthgraph rg-widthgraph-store/worktrees/rg-widthgraph rg-widthgraph-store b4457f45ae14886384472e0316e24e00ba985089 b8bac307b181aae97b83fe1c37f07073d13446a3587e3d42794f36ada772744d - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 b4457f45ae14886384472e0316e24e00ba985089:c2a6ec7715e51c97cf475e6547cd732e93617375:819965d64febb2ad9d7271eef4f940fc15bcbe53 089ee731225554ea5d9ef31127877adb3c343e32:3daca89f7a26f8f285706cb725c47499763a8aa4:0136efd6b04966e7f4f1ddd3051a5b0de3bb9460
drop_worktree wsl rg_arena-host-wt rg_arena-git/worktrees/rg_arena-host-wt rg_arena-git 5e8ede2bb1e0fca3ad26ba1799601e340627f5fa f7809f1d208c74cab5f23c495da8c969cefebc7782f85a04176d75caf0832468 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 5e8ede2bb1e0fca3ad26ba1799601e340627f5fa:3e6b8a8b5ec7a7bbaf3e999b345be9f7ad050e87:22c39b3f5d29b8558d65c493df947774cb958cd4 e289c953eeb50f3ff5840c1129389e5f4d3e5d88:6798b32095f8184b3b9ecde07bd4fe5479ecf8cd:dc97b8538773a903e5231d9955e36d8aa433aa66
drop_worktree wsl rg_draftgraph-ready rg_draftgraph-local/worktrees/rg_draftgraph-ready rg_draftgraph-local fda31840f3f13b15a04c8149bba4ab9e0440ec4d c2a977b9c9ee3a9c317f807c05ec80b5a625a95c424dea2f9d99c9c0ee488204 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 fda31840f3f13b15a04c8149bba4ab9e0440ec4d:b22b98447b3e414e84582adc1df133693f3299a6:e8ebb690df46e01e95ae3bca7c3d442161ad6b3d
drop_worktree wsl rg_draftrunner-delivery rg_draftrunner-meta/worktrees/rg_draftrunner-delivery rg_draftrunner-meta 16e5764b05d1320ff017d5e5c095b8f385433a03 255541cbb46b96027f97e6dfaf5a1c06ca0e016057374ea56e55fa0e3f32427f - 261fc7668ac51aea590f16b5cbb8d342cdd2d7d8d5a58f00b635410acb20d171 16e5764b05d1320ff017d5e5c095b8f385433a03:26154efd9c2f025d9a7c743448acae0ee7b87e5e:bd764ed6cf5187d32cd2aa58b30d19ef05b33ecb 59f0c3d7908f0de21f0e56b17491db9e6fd75c81:b8977b7761baeeee2831efcef5e8289b9c242cfa:d45a3dd007b23b3828056b03338ed8ebeaceef35
drop_worktree wsl rg_flashtiles-wt rg_flashtiles-git/worktrees/rg_flashtiles-wt rg_flashtiles-git 0388813db05ecc2dc7ae2cbfbcbc0d22105e945b de4ac0fb52e3f2487a11486d1d1bc78dc882b6b6a95047a5b1de3c9507429507 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 0388813db05ecc2dc7ae2cbfbcbc0d22105e945b:f20567cb135c0b675a4cbef1f721e62e293a10ef:e0a5c011ce580285423dcba99457fd7fb1295a2d
drop_worktree wsl rg_gdnreplay-host-wt rg_gdnreplay-git/worktrees/rg_gdnreplay-host-wt rg_gdnreplay-git 9b18967e02e7227acec7b05231b74dc801126e2e c4fe1565e90cbe87b164dc7578a364ad4adbb8f1978ea8de6211727b5c932ce2 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 9b18967e02e7227acec7b05231b74dc801126e2e:b9a85b342db25121229528eceafad9cd10ee98b1:6e1a72de911ebb11566ba9ee08d8e76d1ca5fb6b
drop_worktree wsl rg_hy4panel-wt rg_hy4panel-git/worktrees/rg_hy4panel-wt rg_hy4panel-git 75ba6f6aea3c711a2356165f1ea4f67840dcc159 f2076089662ef428696f3588b1ed20b6c736d046ae6f4069015c0f4ef4cc39ad - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 75ba6f6aea3c711a2356165f1ea4f67840dcc159:25c8251f8cccc461e01dec112407ad0c863f95e1:6595a2207fa9c7292c7f4d042c601adb8e44036b d2cf41aac8f5051a31af0ac5cb339cecabaffbc1:5e0e93da69ddaf7164fc232da5606c585d007389:a3cea7e3488996d2c2958473e7bb3862909cecd4
drop_worktree wsl rg_inkkv-commit-wt rg_inkkv-git/worktrees/rg_inkkv-commit-wt rg_inkkv-git 428ea8cc44abf74aae9977ac86fcf70d57ba517a 15f16ef22433666a2412064f97edbc868eca06d282f292bf28726869c61abefa - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 428ea8cc44abf74aae9977ac86fcf70d57ba517a:95946aaec80c97a5f84b0811fac878f0c4d5c697:2896074daac9482cc75d4b2eede5dcaca7013aaf 8c4285a4cc2aebf5130a23f239422d12cc5cc939:f1ae37d3f8557b8091545542afabd20cb06570f1:206b8cbf6e32a4981594c3b17ef5060e9631d963
drop_worktree wsl rg_inkkv-final-wt rg_inkkv-git/worktrees/rg_inkkv-final-wt rg_inkkv-git 47f4638488f14581bdac7df49a316ad952cefeb1 9159f7b0d9b4357c8df3cd9b0dcb96beecd8522367f61de81fca7839d76466c2 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 47f4638488f14581bdac7df49a316ad952cefeb1:95946aaec80c97a5f84b0811fac878f0c4d5c697:2896074daac9482cc75d4b2eede5dcaca7013aaf 2b65ab18369938dadfbb01ed912ce13571bd71dd:f1ae37d3f8557b8091545542afabd20cb06570f1:206b8cbf6e32a4981594c3b17ef5060e9631d963
drop_worktree wsl rg_inkkv-ready-wt rg_inkkv-git/worktrees/rg_inkkv-ready-wt rg_inkkv-git 59c867500d6c418d59c46de89546bd434ce68a9f d5f058d6535225018c0abb4f5f99ecb6e4dbff20376d4c723ce8dad3e1899185 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 59c867500d6c418d59c46de89546bd434ce68a9f:f1ae37d3f8557b8091545542afabd20cb06570f1:206b8cbf6e32a4981594c3b17ef5060e9631d963
drop_worktree wsl rg_keyedsample-wt rg_keyedsample-git/worktrees/rg_keyedsample-wt rg_keyedsample-git 83ef446dc54869aac5109484a8c65b53053d9685 32a5beeb20b71b1caf0d1c1229d5e8ddd832cfa03277b3b48bff9aa82039a906 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 83ef446dc54869aac5109484a8c65b53053d9685:8db7a910d3ef531351d0cdbc6303ab4a5e1e9d07:78a6f38bc19cb140a4f9fb3fcd963577b582548f
drop_worktree wsl rg_longkv rg_longkv-meta.git/worktrees/rg_longkv rg_longkv-meta.git c53a627c10a2395f18ea33858fa87d60f2d5c45e fc2171d5563d1d95457b6fa3ae7d40b6fc5b2b63ae6356dfd17c681044e73f26 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 c53a627c10a2395f18ea33858fa87d60f2d5c45e:b8b2f8bcefbdca2a33a86b5e734d3c38582d3762:090eb63e84b1025c3bbb3b945a5b9744fc36f735
drop_worktree wsl rg_mxfp8-wt rg_mxfp8.git/worktrees/rg_mxfp8-wt rg_mxfp8.git ad20e4b9dbbdfcf50aa3495719cb8f1beb4cbdd2 c9c32d45328559582edc1ee58039f86897c6638b2140076e3e0874fa96bf9ad7 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 ad20e4b9dbbdfcf50aa3495719cb8f1beb4cbdd2:452ffc3094cc8bfb822cb69b87c0e83323cd4ba9:a3fe738619d05542082ee5e77d364df1760faa50
drop_worktree wsl rg_r1union-fix rg_r1union-git/worktrees/rg_r1union-fix rg_r1union-git aec09b81e390a42c6a3a275a4fcd93ea8ac8e537 06ee66197df7d10ab22fed06a922fe9d076947be8ac63dbc5efdf0be0a40e1e0 - a3d40005fc5b72b1a29eae1260bb5122410d02941b82ef4d3382b9ccc198dc32 aec09b81e390a42c6a3a275a4fcd93ea8ac8e537:1a328d02dde6de2ace705748d8e6a856f8ef4922:f99e06ce92682e27ceef2a17fd56c613c2869b20 21685dbebea845ee507e75829f7e07e537a3f243:424f38478a9dfbc5a36a66067b11efd26e403433:19d8c451f603ed50fb1b3ff8018c660dff23a0c7 1a8ed7958b0cf48b950b2a2ac107eaeab7992bed:c675968304ee1554e5e3de9b4246f8676494c7f8:de40cd5acbf2b13b2a33f5a0e23b035ad50b6183
drop_worktree wsl rg_r1union-ready rg_r1union-git/worktrees/rg_r1union-ready rg_r1union-git 21685dbebea845ee507e75829f7e07e537a3f243 40f2a47f9d3f65a0e4950d725f0bd87675b428dcc6a3657d6612d2e998fa23e1 - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 21685dbebea845ee507e75829f7e07e537a3f243:424f38478a9dfbc5a36a66067b11efd26e403433:19d8c451f603ed50fb1b3ff8018c660dff23a0c7 1a8ed7958b0cf48b950b2a2ac107eaeab7992bed:c675968304ee1554e5e3de9b4246f8676494c7f8:de40cd5acbf2b13b2a33f5a0e23b035ad50b6183
drop_worktree wsl rg_r1union-verify rg_r1union-git/worktrees/rg_r1union-verify rg_r1union-git 3678ccb92e07cf1dd9f60f41dfaa31d2012b7c7a 3859291b83a393e065b56b6e0e22b9f02758f858595c10e34d7628d28d52d4aa - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 3678ccb92e07cf1dd9f60f41dfaa31d2012b7c7a:c675968304ee1554e5e3de9b4246f8676494c7f8:de40cd5acbf2b13b2a33f5a0e23b035ad50b6183
drop_worktree wsl rg_residency-wt rg-residency-meta/worktrees/rg_residency-wt rg-residency-meta 941c4fe06d73acdada0653b6b8dad066f4332954 5f91f26790fd2a7a807da50ea24bece25d7ffea94bea1c09765852dea1006c2a - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 941c4fe06d73acdada0653b6b8dad066f4332954:60cf044dc58bebaabd6e93bb7f94d8a53d2bbb92:2e28ecd0396cc5335d0d7eb62ebb7f687199dcb7
drop_worktree wsl rg_routeprune-worktree rg-routeprune-meta/worktrees/rg_routeprune-worktree rg-routeprune-meta b8a5151a583271f402682660f57fe96ae6a9c7e3 c7b2bc50f0df0e79d15d3a31402e79c6c401347a869fd378e342a47bf677110d - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 b8a5151a583271f402682660f57fe96ae6a9c7e3:1fbea14636c0b4d5031a246cd023a8afa5df34aa:1307fca29e16872ccb69ffac175f30ae0a321894 f86491ff0de11bad880742800684b0084e6d8868:79d5f6fef342106db7afd24545bc1dfdd886a71e:59a411c3e9213910b1ff65e8d3332567dbdab8a6
drop_worktree wsl rg_rowmask rg_rowmask-git/worktrees/rg_rowmask rg_rowmask-git 34714050b2aea794fcb492f3e0a95b1f2e27a26e 3953953a127ac1113764ae2596839a53c8a7794fce06d7e9b2108f64c1a1403f - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 34714050b2aea794fcb492f3e0a95b1f2e27a26e:a77e56e7b280aab90fc94b7f03e71b08d4cd72fc:37a744d42a6f8b5242f95bed5fb3231dfcc0b767 e7857b59dd0d0a16f098ae19fdc9043bef24ddc4:b40dac0f580aed6478de0202bf685f1716bda9a7:c586344f1d528b01d2593dacbaaf5e1c4876c4fa
drop_worktree wsl rg_runahead_sparse rg_runahead-git/worktrees/rg_runahead_sparse rg_runahead-git 32cc208556f3be917a8f6ef041afc4d1ab984101 39a6372798e868aa797e1b1c478c7301f3b321a6d8e26684a1f3a36bc6f04ef7 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 32cc208556f3be917a8f6ef041afc4d1ab984101:bf0ab182c748a7309628f173becf66ed7d751418:d117e1399251a5fc8365875acc4870c0cb8afc53
drop_worktree wsl rg_tileplan-wt rg_tileplan-meta/worktrees/rg_tileplan-wt rg_tileplan-meta c08473e009bd596f1c5867b142d2fd4a4bb5860f b53146f10fe14112a85e3bb14764a5c70940ca73bca89f0465007e601ee74a5d - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 c08473e009bd596f1c5867b142d2fd4a4bb5860f:53428dcc85d9e0f2e5eeef2ea212b2c871680398:0d33c58ee70483fb13d01dfb21a8636a9acfc8a9
drop_worktree wsl rg_verifycost-detached rg_verifycost-meta/worktrees/rg_verifycost-detached rg_verifycost-meta df2d7eb39948a766e45c148b4cb90278fdeb2dc7 2d9c0a5583c57ea1d031cba6656aafe495340a3616bb86d7dcd1e9a7ffe609c4 - 6a4f1281a0c64d746cb3c46680d82bfe999e873a71603328dc779363e546d217 df2d7eb39948a766e45c148b4cb90278fdeb2dc7:8fd3a221ae91d6439c8848d4bd7731b4b604bf26:b03e6c8f789c2a3a938d47179e73c70e1bb5767c 1247e480cc4b56e82d7aa707c6ed36aebfaa0c72:558031dd800cabd3e2b0cdb4425c4192b6006b74:b460f4c8523f553049cb0effa2d23119c1509ab2
drop_worktree wsl rg_widecopy-code-wt rg_widecopy.git/worktrees/rg_widecopy-code-wt rg_widecopy.git daf0050d59520eb42ac59b8138cccf58e44091f1 - - e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 daf0050d59520eb42ac59b8138cccf58e44091f1:a4ceda5b577fd0b4e58b7b0e455fbd8b22e270bc:354591b97882f252e75204be771e996b03938df3
```

## Worktrees, clones y exportaciones presentes

| Ruta | Tipo | Tamaño | HEAD | Clase Git | Retención | Evidencia y retención |
| --- | --- | ---: | --- | --- | --- | --- |
| `D:/tmp/agyD-wt` | Worktree | 104.97 MiB | `2fa0f97986bd` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/agyE-wt` | Worktree | 912.00 KiB | `13784c3ae104` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `13784c3ae104` → `6588a1c57936` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/audit-dev-wt` | Worktree | 104.48 MiB | `d89f0b543686` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `d89f0b543686` → `d94c16530222` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/bas3a-wt` | Worktree | 106.36 MiB | `be3efaebab06` | DELETE-OK | DELETE-OK | 5 por patch-id, p. ej. `be3efaebab06` → `d13d132ec277` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/bas_gemma-wt` | Worktree | 104.98 MiB | `396f2f4a60a7` | DELETE-OK | DELETE-OK | 3 por patch-id, p. ej. `396f2f4a60a7` → `7a2a58118886` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/bas_moe-dev-wt` | Worktree | 620.00 KiB | `046714c3dbad` | DELETE-OK | DELETE-OK | 4 por patch-id, p. ej. `046714c3dbad` → `fba65ecd4cd7` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/bas_moe-wt` | Worktree | 104.97 MiB | `2fa0f97986bd` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/brfold0-wt` | Worktree | 104.49 MiB | `9b57727f6ab7` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `9b57727f6ab7` → `638de3362521` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/bx_pair2-dev` | Worktree | 1.89 MiB | `8ec67a2f07c6` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/ciruchk-wt` | Worktree | 106.11 MiB | `70247f33f644` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `70247f33f644` → `e153cd76d4a5` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/dcx_spec-wt` | Worktree | 106.41 MiB | `19155a603747` | DELETE-OK | DELETE-OK | 3 por patch-id, p. ej. `19155a603747` → `7162180b88b7` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/dec_qf-wt` | Worktree | 106.12 MiB | `9aa885bd33b5` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `9aa885bd33b5` → `3b01c8d1a748` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/dev14-kv4cuda-wt` | Worktree | 104.59 MiB | `a4cf7b9761bc` | DELETE-OK | DELETE-OK | 5 por patch-id, p. ej. `a4cf7b9761bc` → `f3eff9b02002` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/drop_dsglm-sparse-wt` | Worktree | 1.38 MiB | `2608cc3d1b0f` | DELETE-OK | DELETE-OK | 3 por patch-id, p. ej. `2608cc3d1b0f` → `4d91867b938a` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/drop_qflash-ready-wt` | Worktree | 1.03 MiB | `0dc006b9a6f0` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `0dc006b9a6f0` → `c4fb623004a5` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/drsweep-wt` | Worktree | 106.12 MiB | `f8bcfe66cdc6` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `f8bcfe66cdc6` → `424e77ee04bb` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/ds-pfprof-wt` | Worktree | 104.48 MiB | `74817b28a278` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `74817b28a278` → `3974235b7a93` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/dx_fuse-wt` | Worktree | 106.32 MiB | `ba389661aad8` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `ba389661aad8` → `bf5596f47c26` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/dx_kvread-wt` | Worktree | 106.29 MiB | `bb3b38a346bf` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `bb3b38a346bf` → `8794233ff6f6` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/fewrow2-wt` | Worktree | 248.00 KiB | `2f5ba6a2d6f1` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `2f5ba6a2d6f1` → `abc9ac9cb6e1` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/fix15-pair` | Worktree | 106.11 MiB | `bfc66c472d1c` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/fix15-qflash` | Worktree | 106.11 MiB | `bfc66c472d1c` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/fix15-wt` | Worktree | 106.11 MiB | `bfc66c472d1c` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/fx_cuda-wt` | Worktree | 107.41 MiB | `727bb02ae569` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/g_o143-wt` | Worktree | 106.12 MiB | `307de1dce852` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `307de1dce852` → `fbea84ccc87a` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/g_o320-host-wt` | Worktree | 1.29 MiB | `b353be21e6d6` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `b353be21e6d6` → `da4c0ed2812d` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/gaps-wt` | Worktree | 360.68 MiB | `7ea3aae68fd7` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/gate11-wt` | Worktree | 106.11 MiB | `bfc66c472d1c` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/glm_dec-wt` | Worktree | 107.25 MiB | `a069b7a8ecf5` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `a069b7a8ecf5` → `77d9e3d62df9` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/glmpf-wt` | Worktree | 106.27 MiB | `8ec67a2f07c6` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/gpudirect-wt` | Worktree | 106.28 MiB | `69b8bb8a6de4` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `69b8bb8a6de4` → `df84fc9f9cdf` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/hot-dual-wt` | Worktree | 106.50 MiB | `f16ebd843d28` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `f16ebd843d28` → `c013cca595cb` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/hy4_gap-wt` | Worktree | 106.46 MiB | `63d752a3121f` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `63d752a3121f` → `a969461c2566` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/hy4pf-wt` | Worktree | 104.48 MiB | `ebeccbb518e9` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `ebeccbb518e9` → `4fcbbcc26c89` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/i14c-b3` | Worktree | 105.93 MiB | `04cf3b3c2354` | DELETE-OK | DELETE-OK | 32 por patch-id, p. ej. `7937fe821c0f` → `5ade5668e5ae` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/i14c-bas2a-wt` | Worktree | 105.80 MiB | `ab5b7e460cb8` | DELETE-OK | DELETE-OK | 1 por árbol Git idéntico · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/i14c-nvfp4` | Worktree | 105.66 MiB | `15ee98b587ae` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `15ee98b587ae` → `d984f020055b` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/i14c-qflash` | Worktree | 105.48 MiB | `a7418711e365` | DELETE-OK | DELETE-OK | 11 por patch-id, p. ej. `a7418711e365` → `40a3e0228f43` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/ink-hip-wt` | Worktree | 104.97 MiB | `a5d1398dd9e3` | DELETE-OK | DELETE-OK | 7 por patch-id, p. ej. `a5d1398dd9e3` → `d3decbbbf6e2` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/ink_gate-wt` | Worktree | 94.44 MiB (índice Git) | `49fc19261e44` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/ink_spec-wt` | Worktree | 94.28 MiB (índice Git) | `6aa6746d09fb` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/inks-attnprep-wt` | Worktree | 75.72 MiB (índice Git) | `00bc24399945` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/inks-prof-wt` | Worktree | 75.72 MiB (índice Git) | `00bc24399945` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/inks-router-wt` | Worktree | 75.72 MiB (índice Git) | `00bc24399945` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/integ14b-base` | Worktree | 92.26 MiB (índice Git) | `2fa0f97986bd` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/integ15-wt` | Worktree | 93.29 MiB (índice Git) | `d1c0c72feaf6` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/integ16-p-calib` | Worktree | 93.29 MiB (índice Git) | `211465988923` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `211465988923` → `30c0e1fbe9f5` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/integ16-p-drds2` | Worktree | 93.30 MiB (índice Git) | `8d1bb35647dd` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `8d1bb35647dd` → `0a89e2e04a70` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/integ16-p-hy4iu4` | Worktree | 93.30 MiB (índice Git) | `a4701032b490` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `a4701032b490` → `9594b3c1b7d9` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/integ16-p-mmslab` | Worktree | 93.31 MiB (índice Git) | `2dde16ebdf08` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `2dde16ebdf08` → `45300e9621f2` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/integ16-p-qslots` | Worktree | 93.33 MiB (índice Git) | `39438ad1f940` | DELETE-OK | DELETE-OK | 2 por árbol Git idéntico · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/integ17-p-bxernie` | Worktree | 93.72 MiB (índice Git) | `5eb7e2471da3` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `5eb7e2471da3` → `a33857e29359` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/kv4cuda-wt` | Worktree | 91.92 MiB (índice Git) | `a4cf7b9761bc` | DELETE-OK | DELETE-OK | 5 por patch-id, p. ej. `a4cf7b9761bc` → `f3eff9b02002` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/lint16-wt` | Worktree | 93.60 MiB (índice Git) | `a3451237a5ff` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/lv_ink-wt` | Worktree | 93.30 MiB (índice Git) | `357e816d569c` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `357e816d569c` → `68abfd120f4b` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/lv_nemo-dev-wt` | Worktree | 267.99 KiB (índice Git) | `1190ecd6ca97` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `1190ecd6ca97` → `1e9ee089b7a4` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/lv_pair-fix-wt` | Worktree | 983.85 KiB (índice Git) | `291db9475b55` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `291db9475b55` → `52d1fcd8d170` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/lv_qf-wt` | Worktree | 1.60 MiB (índice Git) | `36a9981a0f08` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `36a9981a0f08` → `3d12196e3b6a` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/lvsweep-wt` | Worktree | 93.29 MiB (índice Git) | `bfc66c472d1c` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/meas_rtx-wt` | Worktree | 84.38 MiB (índice Git) | `ca2de6ae8393` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/merge-agyE-wt` | Worktree | 92.26 MiB (índice Git) | `2fa0f97986bd` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/mia_hw-wt` | Worktree | 93.44 MiB (índice Git) | `fa0b42672d74` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `fa0b42672d74` → `6beb436357ed` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/mia_sw-wt` | Worktree | 93.44 MiB (índice Git) | `b2a5705214bd` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `b2a5705214bd` → `53bbf5199375` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/mm-cuda-M7` | Worktree | 90.45 MiB (índice Git) | `7ea3aae68fd7` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/mr_qflash-wt` | Worktree | 94.32 MiB (índice Git) | `1fce665d70b5` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/packbits-wt` | Worktree | 93.45 MiB (índice Git) | `d56b684c6f13` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `d56b684c6f13` → `eec8c2e2edd2` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/pair-multi-wt` | Worktree | 91.82 MiB (índice Git) | `6673ae9738cc` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/pair_rtx-wt` | Worktree | 93.62 MiB (índice Git) | `ea7f0431abae` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `ea7f0431abae` → `26d5105a6da7` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/qf-beat-wt` | Worktree | 92.73 MiB (índice Git) | `0ab729bc57a8` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `0ab729bc57a8` → `5b620a86e8af` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/qf-beat2-gdn-wt` | Worktree | 92.73 MiB (índice Git) | `99c12d5b67c1` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `99c12d5b67c1` → `1444a49eea5b` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/qf-beat2-wt` | Worktree | 92.74 MiB (índice Git) | `062a9c976f40` | DELETE-OK | DELETE-OK | 3 por patch-id, p. ej. `062a9c976f40` → `1444a49eea5b` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/qf_clipf-wt` | Worktree | 91.82 MiB (índice Git) | `d0823a58d4a9` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/qpipe-wt` | Worktree | 93.61 MiB (índice Git) | `9fbb5f698a28` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `9fbb5f698a28` → `5ac26ceaba22` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rec-guard-bor-wt` | Worktree | 91.81 MiB (índice Git) | `8ad9c40c494d` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `8ad9c40c494d` → `d34a0776272b` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/retire_a-wt` | Worktree | 91.82 MiB (índice Git) | `50bf6c0cf39a` | DELETE-OK | DELETE-OK | 7 por patch-id, p. ej. `50bf6c0cf39a` → `a61d271285ee` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg-cuda-7067c20` | Worktree | 91.81 MiB (índice Git) | `7067c2046f4f` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg-hipslots-wt` | Worktree | 68.00 MiB | `1fce665d70b5` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg-residency-impl` | Worktree | 15.65 MiB | `1fce665d70b5` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_draftrunner-wt` | Worktree | 94.32 MiB (índice Git) | `1fce665d70b5` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_inkkv-wt` | Worktree | 94.32 MiB (índice Git) | `1fce665d70b5` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_r1union-wt` | Worktree | 94.32 MiB (índice Git) | `1fce665d70b5` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rival_gap-wt` | Worktree | 91.82 MiB (índice Git) | `abbdbba00699` | DELETE-OK | DELETE-OK | 4 por patch-id, p. ej. `abbdbba00699` → `00eecf63fd23` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rtx15-wt` | Worktree | 93.29 MiB (índice Git) | `bde054f4735b` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `bde054f4735b` → `d8c6e65cdd50` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rtx15b-tma` | Worktree | 93.30 MiB (índice Git) | `2b030fbcc9a3` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `2b030fbcc9a3` → `45e0157dc07d` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/scale4-wt` | Worktree | 93.44 MiB (índice Git) | `7ef662d2a871` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `7ef662d2a871` → `f771d2a81250` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/scl-bind-base-wt` | Worktree | 91.81 MiB (índice Git) | `f9dd18d784c8` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/scl-bind-wt` | Worktree | 91.96 MiB (índice Git) | `45036c26f7f6` | DELETE-OK | DELETE-OK | 7 por patch-id, p. ej. `45036c26f7f6` → `857413a60f4e` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/spill-fix-wt` | Worktree | 93.29 MiB (índice Git) | `11311127428d` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/srvcli-host-wt` | Worktree | 93.43 MiB (índice Git) | `8ec67a2f07c6` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/tm-glm_rtx2-base` | Worktree | 89.51 MiB (índice Git) | `61c25610c06d` | DELETE-OK | DELETE-OK | Todas las puntas alcanzables en la base · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/tmafix-wt` | Worktree | 93.30 MiB (índice Git) | `09f083530d39` | DELETE-OK | DELETE-OK | 1 por patch-id, p. ej. `09f083530d39` → `f7dc9961a4f9` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/vllm_pair-wt` | Worktree | 153.55 KiB (índice Git) | `d4cceb3c4f4b` | DELETE-OK | DELETE-OK | 2 por patch-id, p. ej. `d4cceb3c4f4b` → `0c17a2bb528f` · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/agy-dev-wt` | Worktree | 105.80 MiB | `ba95d448747c` | KEEP | KEEP | 1 fuera de main y READY. inkling2: Q-gate rewind relies on the slot-0 sequence counter for DSpark (restart_sequence was removed by the per-slot taps change) `3e9433f3a05a`. 1 por patch-id, p. ej. `a84c8bdd5a2e` → `092f9354c36c` |
| `D:/tmp/agyA-local` | Clon/raíz | 1.60 MiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/agyA-wt` | Worktree | 104.97 MiB | `d8859a72696c` | KEEP | KEEP | 5 fuera de main y READY. Record shared transport startup controls through envcfg `ccefbd385bc5`. 8 por patch-id, p. ej. `d8859a72696c` → `257197f12af3` |
| `D:/tmp/agyB-wt` | Worktree | 104.99 MiB | `678fcebf7597` | KEEP | KEEP | 8 fuera de main y READY. bench: share an opt-in per-node lease between build and GPU turns `7351f8e44d92`. 6 por patch-id, p. ej. `678fcebf7597` → `d94c16530222` |
| `D:/tmp/agyC-wt` | Worktree | 924.00 KiB | `d726a4182679` | KEEP | KEEP | 1 fuera de main y READY. Vote on prefix-cache memory pressure across both ranks `d726a4182679` |
| `D:/tmp/agyD-handoff-wt` | Worktree | 776.00 KiB | `681f8c157acf` | KEEP | KEEP | 3 fuera de main y READY. Allow budgeted warm-up samples in shared arm selection `681f8c157acf` |
| `D:/tmp/agyD-ready-wt` | Worktree | 1.19 MiB | `9fbc063afadb` | KEEP | KEEP | 4 fuera de main y READY. Allow budgeted warm-up samples in shared arm selection `9fbc063afadb` |
| `D:/tmp/agym-wt` | Worktree | 106.31 MiB | `8ab322eaa599` | KEEP | KEEP | 1 fuera de main y READY. minimax: add opt-in packed prefill and slot-owned cohort drafting `8ab322eaa599`. 4 por patch-id, p. ej. `18c0c247825e` → `989fc98ecc09` |
| `D:/tmp/aud-pkg-wt` | Export | 79.53 MiB (parcial) | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/audit-wt` | Worktree | 97.84 MiB | `1f0539b1a292` | KEEP | KEEP | 272 fuera de main y READY. Lower the layering allowlist for the GLM MoE shared binds `2381ac90e535` · Registro mutuo pendiente de validar |
| `D:/tmp/audit_ComfyUI-H3-Motion-Context` | Clon/raíz | 500.00 KiB | `c140ae99b8c3` | KEEP | KEEP | Historia independiente de Strix. Initial release: clip chaining for MiniMax H3 with true audio continuation 2aabbccd8f58 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/auditopen-wt` | Worktree | 104.49 MiB | `a6b59299afc4` | DELETE-OK | KEEP | 4 por patch-id, p. ej. `a6b59299afc4` → `6ba2ead8f8fe` · Registro mutuo pendiente de validar |
| `D:/tmp/bas2a-wt` | Worktree | 105.48 MiB | `1fcedd67ca03` | KEEP | KEEP | 1 fuera de main y READY. Widen Inkling cohorts and verify through shared row kernels `1fcedd67ca03` |
| `D:/tmp/bas2b-wt` | Worktree | 105.46 MiB | `8e525b10429d` | KEEP | KEEP | 2 fuera de main y READY. Schedule paged prefill with deeper asynchronous staging `e15dd261d582`. 2 por patch-id, p. ej. `8e525b10429d` → `573f94c69b34` |
| `D:/tmp/bas3b-wt` | Worktree | 106.35 MiB | `a287f69de534` | KEEP | KEEP | 2 fuera de main y READY. core: add residual attention, tensor index scores and Engram projection candidates `9b67ad43e2b3`. 7 por patch-id, p. ej. `a287f69de534` → `45659a388c66` |
| `D:/tmp/bas_gemma-git` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/bas_ink-wt` | Worktree | 105.01 MiB | `82a44315cebe` | KEEP | KEEP | 6 fuera de main y READY. Feed the shared 128x128 Q8 IMMA prefill tile with TMA `82a44315cebe` |
| `D:/tmp/bas_kern-fast-wt` | Gitdir ausente | 9.01 MiB | `2fa0f97986bd` | KEEP | KEEP | Gitdir inaccesible: /mnt/d/tmp/bas_kern-fast.git/.git/worktrees/bas_kern-fast-wt · Sin worktree retirable y verificable |
| `D:/tmp/bas_kern-wt` | Worktree | 105.17 MiB (parcial) | `3c42e085306a` | KEEP | KEEP | 1 fuera de main y READY. Add an opt-in FP16 residual-query decode form `0f16b32ea3f6`. 3 por patch-id, p. ej. `3c42e085306a` → `6b6e25b09d94` |
| `D:/tmp/bas_qwen-git` | Clon/raíz | 1.47 MiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/bas_qwen-wt` | Worktree | 104.98 MiB | `a22533e541ce` | KEEP | KEEP | 1 fuera de main y READY. Admit opt-in 32-row dense packed forwards on HIP `a22533e541ce`. 2 por patch-id, p. ej. `a95b099f84a0` → `7325e6ea01c5` |
| `D:/tmp/basalt-0.5.5/src` | Clon/raíz | 17.09 MiB (índice Git) | `ff0b978d2ee9` | KEEP | KEEP | Commit o padre inaccesible 2a722956396a0495866a5e3c711a3cbbe0535bad · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/basalt-0.5.7/src` | Clon/raíz | 18.07 MiB (índice Git) | `400b411c5803` | KEEP | KEEP | Commit o padre inaccesible a504d8399786267b560e943179fafbb45a6ce4ee · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/basalt-0.6.0/src` | Clon/raíz | 21.81 MiB (índice Git) | `111b050dac1f` | KEEP | KEEP | Commit o padre inaccesible f16fec7c8ab46206bce16776a41780f100464d55 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/batch_fix-wt` | Worktree | 106.38 MiB | `dce658508d0d` | KEEP | KEEP | 4 fuera de main y READY. gemma4: share prefill group admission across packed routes `fc0db96daa94`. 8 por patch-id, p. ej. `dce658508d0d` → `4a9ca2da8c90` |
| `D:/tmp/batchall-wt` | Worktree | 106.32 MiB | `d7425f099cc1` | KEEP | KEEP | 1 fuera de main y READY. glm: grouped prompt admission on the shared cohort (prefill_mtp_group) `d7425f099cc1`. 2 por patch-id, p. ej. `10f3046bc428` → `1b6268cf58f9` |
| `D:/tmp/brfold1-wt` | Worktree | 16.30 MiB | `b69fbc320b44` | KEEP | KEEP | 2 fuera de main y READY. Fold fewrow/gemm: add opt-in shared CUDA dense row schedules `b69fbc320b44`. 2 por patch-id, p. ej. `6131b00c59f8` → `afe13aa945e6` |
| `D:/tmp/brfold2-wt` | Worktree | 104.51 MiB | `7a5b799a873c` | KEEP | KEEP | 3 fuera de main y READY. Fold ink_fs/tiers: allow an explicit block drafter in Inkling serving `7a5b799a873c`. 3 por patch-id, p. ej. `ef457de71f19` → `5b3a7444f08f` |
| `D:/tmp/brfold3-wt` | Gitdir ausente | 104.49 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/brfold3-read/worktrees/brfold3-wt · Sin worktree retirable y verificable |
| `D:/tmp/brfold4-wt` | Worktree | 104.59 MiB | `ffaa473e26a7` | KEEP | KEEP | 4 fuera de main y READY. Group Qwen HIP slot recurrence in the shared launcher (ms_kern/hip) `0b71d00cfd71`. 2 por patch-id, p. ej. `ffaa473e26a7` → `9e0b4bfce81e` |
| `D:/tmp/brt-port-ctl` | Worktree | 107.30 MiB | `4b23dbcbf38b` | KEEP | KEEP | 1 fuera de main y READY. pair: shared control channel frame, lockstep acceptance and failure notice `4b23dbcbf38b` |
| `D:/tmp/brt-port-g4` | Worktree | 107.34 MiB | `ad6e75909dad` | KEEP | KEEP | 1 fuera de main y READY. Gemma 4 serve: opt-in route on the shared multi-request decoder (STRIX_G4_SERVE_COHORT=1) `ad6e75909dad` |
| `D:/tmp/brt-port-res` | Worktree | 107.30 MiB | `21cc9b68b067` | KEEP | KEEP | 1 fuera de main y READY. Make the layering allowlist enforce shrink-only against a base revision and report exceptions per family `21cc9b68b067` |
| `D:/tmp/brt2-g13` | Worktree | 107.49 MiB | `85d32fe63a12` | KEEP | KEEP | 4 fuera de main y READY. xport: shared bulk channel, half-sum finish and MiniMax serve prefill exchanger attach `85d32fe63a12` |
| `D:/tmp/brt2-g17` | Worktree | 108.35 MiB | `f3b3cfa238ee` | KEEP | KEEP | 4 fuera de main y READY. profile: MiniMax product defaults carry evidence classes; sealed bands bind scope, held-out lengths, binary and drafter `f3b3cfa238ee` |
| `D:/tmp/brt2-g25` | Worktree | 107.48 MiB | `bc19a7d054c0` | KEEP | KEEP | 3 fuera de main y READY. Gemma 4 serve: opt-in route on the shared multi-request decoder (STRIX_G4_SERVE_COHORT=1) `bc19a7d054c0` |
| `D:/tmp/brt2-port` | Worktree | 107.50 MiB | `5cc5d8f141c0` | KEEP | KEEP | 14 fuera de main y READY. MiniMax route audit: receipt re-hashed after the br_triage2 ports (pair control channel G11: pair_round.hpp, minimax_control.hpp, minimax_rank_main.cpp; shared bulk channel G13: src/xport wire/framed/half-sum/transport/ds41 adapter, pfx exchange/route and the new pf_startup.hpp, engine.hip, serve_runtime.cpp; evidence classes G17: mm_defaults.{hpp,cpp}). Same bytes on the wire; one serve selector change: STRIX_MM_PFX=off now also disables the serve prefill exchanger (it was ignored in serve). `e99f7490f613` |
| `D:/tmp/bx_cuda-wt` | Worktree | 106.34 MiB | `23a3cb6d1f16` | KEEP | KEEP | 3 fuera de main y READY. gemma4: share prefill group admission across packed routes `f5b4302d14f7`. 6 por patch-id, p. ej. `23a3cb6d1f16` → `4a9ca2da8c90` |
| `D:/tmp/bx_cuda2-sparse-wt` | Worktree | 844.00 KiB | `8ec67a2f07c6` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · 7110 entradas locales o ignoradas (`D  .gitattributes`, `D  .github/workflows/backend-intel.yml`) |
| `D:/tmp/bx_cuda2-wt` | Worktree | 21.85 MiB | `8ec67a2f07c6` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado. 7125 entradas locales o ignoradas (`D  .gitattributes`, `D  .github/workflows/backend-intel.yml`) |
| `D:/tmp/bx_ernie-wt` | Worktree | 106.38 MiB | `d28d1ef7dc76` | KEEP | KEEP | 3 fuera de main y READY. Serve ERNIE HIP cohorts on one node and the layer pair `d28d1ef7dc76`. 3 por patch-id, p. ej. `c1e3f4c28d20` → `effb08c47cb6` |
| `D:/tmp/bx_pair-wt` | Worktree | 106.36 MiB | `463347935e03` | KEEP | KEEP | 2 fuera de main y READY. qwen35: serve packed HIP slots across a layer pair `14fd6393d6f0`. 4 por patch-id, p. ej. `463347935e03` → `ac635935a47a` |
| `D:/tmp/bx_pair2-wt` | Worktree | 21.13 MiB | `8ec67a2f07c6` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado. 7125 entradas locales o ignoradas (`D  .gitattributes`, `D  .github/workflows/backend-intel.yml`) |
| `D:/tmp/cfgdef-wt` | Gitdir ausente | 106.34 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/cfgdef-git/worktrees/cfgdef-wt · Sin worktree retirable y verificable |
| `D:/tmp/ciru-wt` | Worktree | 103.34 MiB | `1c5a556d7b21` | KEEP | KEEP | 160 fuera de main y READY. Node ctest fixes: the shared HIP embedding rows and KV publication headers listed as native, the Qwen MTP K/V comment no longer reads as a dense call to the source audit `1c5a556d7b21` |
| `D:/tmp/cluster-opus-spec/wave4/audit_map-repo` | Clon/raíz | 89.52 MiB (índice Git) | `3771f5deeb86` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/auditopen-wt` | Clon/raíz | 91.84 MiB (índice Git) | `96c25f877abe` | KEEP | KEEP | 1 fuera de main y READY. Close transport and shard audit gaps `96c25f877abe` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/docs_x-repo` | Clon/raíz | 88.58 MiB (índice Git) | `c19f1632ed3f` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/docs_y-repo` | Clon/raíz | 89.50 MiB (índice Git) | `22be121546bf` | KEEP | KEEP | 49 fuera de main y READY. Document resolved tier levers and drafter selection `22be121546bf` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dr_cuda-repo` | Clon/raíz | 89.52 MiB (índice Git) | `00d7aa6bc95b` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dr_ds-repo` | Clon/raíz | 89.51 MiB (índice Git) | `a1d4d034ebae` | KEEP | KEEP | 118 fuera de main y READY. Select DeepSeek batch and served draft arms per request `e8fc9f2c16ac` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dr_ernie-repo` | Clon/raíz | 184.98 MiB (índice Git) | `0e4207300e51` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dr_glm-repo` | Clon/raíz | 89.52 MiB (índice Git) | `4cad221ca26c` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dr_hy4-repo` | Clon/raíz | 89.54 MiB (índice Git) | `c812b0fd5740` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dr_minimax-repo` | Clon/raíz | 89.52 MiB (índice Git) | `de6af7ea8cff` | KEEP | KEEP | 5 fuera de main y READY. Bind MiniMax Flash default drafting to shared lanes `de6af7ea8cff` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dr_qwen-repo` | Clon/raíz | 89.55 MiB (índice Git) | `8b847afd129c` | KEEP | KEEP | 19 fuera de main y READY. Bind Flash Next lookup and served MTP defaults `8b847afd129c` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dr_small-repo` | Clon/raíz | 89.54 MiB (índice Git) | `d7739546509f` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/dup_x-repo` | Clon/raíz | 88.87 MiB (índice Git) | `68f257e57c4d` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/ec_attn-repo` | Clon/raíz | 89.52 MiB (índice Git) | `3b3d94cbccf8` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/ec_dense-repo` | Clon/raíz | 184.68 MiB (índice Git) | `bbb336c5666b` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/ec_moe-repo` | Clon/raíz | 184.68 MiB (índice Git) | `49b80fd2d309` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/ec_session-repo` | Clon/raíz | 184.68 MiB (índice Git) | `00f24cd2f2bc` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/ernie_clean-repo` | Clon/raíz | 89.52 MiB (índice Git) | `58e0d5d126f4` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/ernie_ddraft-repo` | Clon/raíz | 89.99 MiB (índice Git) | `687d3173d9ed` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/ernie_dlb-repo` | Clon/raíz | 90.00 MiB (índice Git) | `8d7b4e45fa7e` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/ernie_dstep-repo` | Clon/raíz | 90.01 MiB (índice Git) | `59bc409dc024` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/kv_ds-repo` | Clon/raíz | 90.42 MiB (índice Git) | `e0434b072902` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/kv_ernie-repo` | Clon/raíz | 90.42 MiB (índice Git) | `5d812b738da8` | KEEP | KEEP | 127 fuera de main y READY. Bind ERNIE attention rows to shared buffer ownership `5d812b738da8` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/kv_glm-repo` | Clon/raíz | 90.42 MiB (índice Git) | `7045150dea61` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/kv_ink-repo` | Clon/raíz | 90.42 MiB (índice Git) | `f45dc674b3ae` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/kv_mm-repo` | Clon/raíz | 90.42 MiB (índice Git) | `cc14ed8593e0` | KEEP | KEEP | 128 fuera de main y READY. Bind H3 host key rows to the shared cache layout `cc14ed8593e0` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/kv_qwen-repo` | Clon/raíz | 90.41 MiB (índice Git) | `bd1816fc4d46` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/kv_small-repo` | Clon/raíz | 90.41 MiB (índice Git) | `d73afcd5b51e` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/allon-local` | Clon/raíz | 87.43 MiB (índice Git) | `78709008f7a3` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-a` | Worktree | 86.29 MiB (índice Git) | `ff83b04c466b` | KEEP | KEEP | 61 fuera de main y READY. Share closing prefill response headers `ff83b04c466b` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-b` | Worktree | 86.29 MiB (índice Git) | `cb97a4b504e6` | KEEP | KEEP | 74 fuera de main y READY. Move GLM rank defaults into the model library `cb97a4b504e6` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-c` | Worktree | 86.04 MiB (índice Git) | `2a9e22f5bf19` | KEEP | KEEP | 3 fuera de main y READY. Share FP8 block admission across weight and DeepSeek readers `2a9e22f5bf19` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-d` | Worktree | 86.29 MiB (índice Git) | `5a60ec780fb8` | KEEP | KEEP | 58 fuera de main y READY. Count Qwen launcher fragments in the layering ratchet `5a60ec780fb8` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-e` | Worktree | 86.29 MiB (índice Git) | `7d159e1caaef` | KEEP | KEEP | 59 fuera de main y READY. Bind the Inkling vision projector to declared text width `7d159e1caaef` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-f` | Worktree | 86.29 MiB (índice Git) | `5066ad415550` | KEEP | KEEP | 59 fuera de main y READY. Bind serving media policy reads to the shared resolver `5066ad415550` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-local` | Clon/raíz | 86.30 MiB (índice Git) | `0bb391eb7d82` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-maint` | Worktree | 86.04 MiB (índice Git) | `81e444072d86` | KEEP | KEEP | 2 fuera de main y READY. Bind o200k table generation to the shared Unicode ranges `81e444072d86` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b1-local` | Clon/raíz | 90.42 MiB (índice Git) | `63e7d6a07036` | KEEP | KEEP | 122 fuera de main y READY. Share pair control and publish terminal rank failures `63e7d6a07036` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b2-local` | Clon/raíz | 90.40 MiB (índice Git) | `5b9672aee815` | KEEP | KEEP | 120 fuera de main y READY. Bind MiniMax served ranks to the shared HIP start gate `5b9672aee815` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b3-local` | Clon/raíz | 90.40 MiB (índice Git) | `b52058f1a2e1` | KEEP | KEEP | 120 fuera de main y READY. Bound the shared FP8 attention tail to live keys `b52058f1a2e1` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b4-work` | Clon/raíz | 90.40 MiB (índice Git) | `403112c3c5cc` | KEEP | KEEP | 121 fuera de main y READY. Share safetensors pack readers and load policies `403112c3c5cc` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b5-local` | Clon/raíz | 90.40 MiB (índice Git) | `48a83ff09bca` | KEEP | KEEP | 120 fuera de main y READY. STATE-03 Route Gemma environment reads through the shared lookup `48a83ff09bca` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b6-local` | Clon/raíz | 90.40 MiB (índice Git) | `e4c69f50cc46` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b7-local` | Clon/raíz | 90.41 MiB (índice Git) | `5bdc418b8394` | KEEP | KEEP | 121 fuera de main y READY. Select resident decode weights from the admitted request extent `5bdc418b8394` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b8-src` | Clon/raíz | 90.41 MiB (índice Git) | `699dfc5a35f5` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_b9-local` | Clon/raíz | 90.42 MiB (índice Git) | `0b489f4dc061` | KEEP | KEEP | 121 fuera de main y READY. Share bilateral prefill import commit between pair servers `e11b1c34959f` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix-local` | Clon/raíz | 85.62 MiB (índice Git) | `353e024ddfe8` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix-local/aud_fix-arch-work` | Worktree | 85.59 MiB (índice Git) | `babac6f86208` | KEEP | KEEP | 337 fuera de main y READY. Cover counted switch baselines in CLI tests `babac6f86208` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix-local/aud_fix-num-work` | Worktree | 85.59 MiB (índice Git) | `1c591bc17560` | KEEP | KEEP | 335 fuera de main y READY. Preserve the ordinary quality receipt envelope `1c591bc17560` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix-local/aud_fix-tier-work` | Worktree | 85.59 MiB (índice Git) | `db1115ade3f0` | KEEP | KEEP | 335 fuera de main y READY. Expect qualification stamps on explicit Qwen switches `db1115ade3f0` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix2-local` | Clon/raíz | 44.00 KiB | — | KEEP | KEEP | HEAD sin commit y sin refs o reflogs con commits · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix3-base-work` | Worktree | 85.97 MiB (índice Git) | `3d9c562ea99f` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix3-ci-work` | Worktree | 85.98 MiB (índice Git) | `5359d37251ef` | KEEP | KEEP | 10 fuera de main y READY. Keep argument checks in the sharding fixture `5359d37251ef` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix3-dev-work` | Worktree | 85.97 MiB (índice Git) | `86b2cc05cb96` | KEEP | KEEP | 7 fuera de main y READY. Bind the MiniMax host fixture to the shared device catalogue `86b2cc05cb96` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix3-local` | Clon/raíz | 85.99 MiB (índice Git) | `c2944ef88e3f` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix3-num-work` | Worktree | 85.98 MiB (índice Git) | `61aab0c6694a` | KEEP | KEEP | 1 fuera de main y READY. Test attention independence from the FP8 shadow tail `61aab0c6694a` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/band_kit-local` | Clon/raíz | 85.50 MiB (índice Git) | `4810a38becc6` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/br_sweep-repo` | Clon/raíz | 90.46 MiB (índice Git) | `fc08a1902d3d` | KEEP | KEEP | 169 fuera de main y READY. Add opt-in checkpoint and weight metadata policies `fc08a1902d3d` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/br_x-local` | Clon/raíz | 74.90 MiB (índice Git) | `e4ebbc5a72f2` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/branches/cxland-g4-work` | Clon/raíz | 80.10 MiB (índice Git) | `3b9f7988fd62` | KEEP | KEEP | Historia independiente de Strix. bootstrap offline Strix Halo engine lab c83e10b3dd66 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/cand_x-local` | Clon/raíz | 85.85 MiB (índice Git) | `907099cb84e1` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/ciru_x-graph` | Clon/raíz | 86.10 MiB (índice Git) | `0e92dc637f95` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/ciru_x-local` | Clon/raíz | 86.05 MiB (índice Git) | `cffbfe55725b` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/merge/covtests-wt` | Worktree | 91.82 MiB (índice Git) | `58539361b166` | KEEP | KEEP | 1 fuera de main y READY. Cover shared serving state and scheduling on the host `58539361b166` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-cpu-merge-recheck` | Worktree | 86.34 MiB (índice Git) | `5b8109880f9a` | KEEP | KEEP | 65 fuera de main y READY. Complete portable CPU operator dispatch `d1c91d72090f` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-cpu-refs` | Worktree | 86.29 MiB (índice Git) | `8a91791dccc3` | KEEP | KEEP | 61 fuera de main y READY. Explain experimental GPU reference refusals at startup `8a91791dccc3` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-cuda-work` | Worktree | 86.30 MiB (índice Git) | `40eb801bd4fd` | KEEP | KEEP | 60 fuera de main y READY. Separate portable CUDA builds from native NVFP4 images `40eb801bd4fd` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-hip-catalog-work` | Worktree | 86.31 MiB (índice Git) | `30cbaa18f8ba` | KEEP | KEEP | 61 fuera de main y READY. Resolve generic HIP admission by hardware capability `30cbaa18f8ba` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/docs13-wt` | Worktree | 91.22 MiB (índice Git) | `e150a7822bdd` | KEEP | KEEP | 123 fuera de main y READY. attn_core attend: the packed narrow-cache read keeps one dot and one update per kernel `4936ea051b54`. 2 por patch-id, p. ej. `e150a7822bdd` → `72891368fbb5` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ec_attn-bind` | Worktree | 184.68 MiB (índice Git) | `52da0fd7a937` | KEEP | KEEP | 55 fuera de main y READY. Bind latent and compressed attention to the shared flash launcher `52da0fd7a937` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev` | Worktree | 88.04 MiB (índice Git) | `50fbe67fc586` | KEEP | KEEP | 105 fuera de main y READY. Honour the hyper-connection RMS eps placement on HIP `50fbe67fc586` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev2` | Worktree | 88.09 MiB (índice Git) | `aaea80b587d0` | KEEP | KEEP | 119 fuera de main y READY. Record the ERNIE head fixture receipt `aaea80b587d0` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev2-shared` | Worktree | 87.76 MiB (índice Git) | `e40986b1a86a` | KEEP | KEEP | 4 fuera de main y READY. Let a norm Traits round the numerator over the FP32 variance `e40986b1a86a` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev3` | Worktree | 88.13 MiB (índice Git) | `31c3253f5c01` | KEEP | KEEP | 69 fuera de main y READY. Keep the ERNIE attention layers across chats and restart them at position 0 `31c3253f5c01` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev3-attn` | Worktree | 88.15 MiB (índice Git) | `44341dea64ed` | KEEP | KEEP | 70 fuera de main y READY. wip debug snapshots `44341dea64ed` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev3-ffn` | Worktree | 88.15 MiB (índice Git) | `c10b6ed871cd` | KEEP | KEEP | 73 fuera de main y READY. Report where the ffn fixture differences sit and the route weight deviation `c10b6ed871cd` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev3-integ` | Worktree | 88.21 MiB (índice Git) | `dc7929a56ba3` | KEEP | KEEP | 82 fuera de main y READY. Merge branch 'ernie_dev3/device' into ernie_dev3/integ `dc7929a56ba3` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_e-attention` | Worktree | 86.07 MiB (índice Git) | `edda2af125c8` | KEEP | KEEP | 4 fuera de main y READY. Split latent keys and values within each head `edda2af125c8` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_e-pack` | Worktree | 86.06 MiB (índice Git) | `d326de2bd380` | KEEP | KEEP | 1 fuera de main y READY. Capture ERNIE expert moments and compare host pack slices `d326de2bd380` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_e-pair` | Worktree | 86.08 MiB (índice Git) | `52441a0cf7cc` | KEEP | KEEP | 1 fuera de main y READY. Describe and admit the ERNIE pair layer cut `52441a0cf7cc` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_g-head` | Worktree | 86.24 MiB (índice Git) | `d523de6701b7` | KEEP | KEEP | 17 fuera de main y READY. Define the learned vocabulary activation and its rounding `d523de6701b7` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_g-quant` | Worktree | 86.24 MiB (índice Git) | `602092a70147` | KEEP | KEEP | 16 fuera de main y READY. Separate prompt framing and minimum output probes `602092a70147` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_g-scale` | Worktree | 86.24 MiB (índice Git) | `602092a70147` | KEEP | KEEP | 16 fuera de main y READY. Separate prompt framing and minimum output probes `602092a70147` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_i-attn` | Worktree | 86.55 MiB (índice Git) | `551802895932` | KEEP | KEEP | 35 fuera de main y READY. Cover repeated compression and head mix boundaries `551802895932` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_i-hcspec` | Worktree | 86.54 MiB (índice Git) | `e35c19d1d95b` | KEEP | KEEP | 34 fuera de main y READY. Exercise bundled and chain draft readouts through shared scheduling `e35c19d1d95b` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_i-moe` | Worktree | 86.53 MiB (índice Git) | `b8b24d190c59` | KEEP | KEEP | 34 fuera de main y READY. Clamp the split router denominator before expert gains `b8b24d190c59` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_a-wt/a2` | Worktree | 87.76 MiB (índice Git) | `c17ba97206de` | KEEP | KEEP | 261 fuera de main y READY. Qwen MoE route I8: decline the tier split and the down LDS epilogue `c17ba97206de` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_a-wt/b12` | Worktree | 87.76 MiB (índice Git) | `d4878ddebbba` | KEEP | KEEP | 262 fuera de main y READY. CLI tests: every README strix run / strix-serve command resolves through the launcher dry run; Qwen tier arguments stay route-neutral `d4878ddebbba` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_a-wt/b3` | Worktree | 87.75 MiB (índice Git) | `8589250e2821` | KEEP | KEEP | 260 fuera de main y READY. State the INT8 global KV shadow TURBO scope and read the case list through envcfg `8589250e2821` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_a-wt/c` | Worktree | 87.76 MiB (índice Git) | `1355ad8feba3` | KEEP | KEEP | 262 fuera de main y READY. Inkling server: the HIP tall chunk leaves EXACT and is admitted in FAST and TURBO `1355ad8feba3` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_a-wt/d` | Worktree | 87.81 MiB (índice Git) | `dc3fa279ef5b` | KEEP | KEEP | 270 fuera de main y READY. Gemma 4 decode attention: per-request form (TURBO band rows) in the shared attention pass; server resolves the CLI band rows per request, open deviation removed `dc3fa279ef5b` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_a-wt/p2` | Worktree | 87.76 MiB (índice Git) | `4ca44511cbdf` | KEEP | KEEP | 264 fuera de main y READY. all_on data: the INT8 KV shadow row states its real gate (TURBO pass); KV precision stays an explicit toggle `88471a6b0ecf` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/b2` | Worktree | 88.21 MiB (índice Git) | `30a9579ce671` | KEEP | KEEP | 131 fuera de main y READY. MiniMax legacy serve links the launcher's inspection bindings with the data directory resolver `30a9579ce671`. 1 por árbol Git idéntico · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/cuda` | Worktree | 88.59 MiB (índice Git) | `4d5a2c65f388` | KEEP | KEEP | 199 fuera de main y READY. Dense low-bit bench: the weight format switch names the FP8 row format (e4m3_b128), which this bench does not measure `4d5a2c65f388`. 1 por árbol Git idéntico · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/e1` | Worktree | 88.07 MiB (índice Git) | `cc455e6a448c` | KEEP | KEEP | 63 fuera de main y READY. HC: drop the feature interleave helper; the residual probe that used it is gone `cc455e6a448c` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/e2` | Worktree | 88.06 MiB (índice Git) | `73c44eac1a0b` | KEEP | KEEP | 56 fuera de main y READY. Move the HCA and selected-latent attention layer forms to the shared attention home `73c44eac1a0b` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/e3` | Worktree | 88.05 MiB (índice Git) | `b20ccee33748` | KEEP | KEEP | 59 fuera de main y READY. Write measured pack descriptions, slice plans and packed overrides from shared weight and MoE homes `b20ccee33748` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/ink` | Worktree | 87.84 MiB (índice Git) | `29471301347f` | KEEP | KEEP | 23 fuera de main y READY. All-on applied record: bind engaged() at admission of Inkling HIP, SP4 head, rows-select, verify rows, pinned replies and sampled MTP levers `29471301347f` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/q` | Worktree | 87.88 MiB (índice Git) | `38d86125161b` | KEEP | KEEP | 23 fuera de main y READY. Qwen HIP all-on record: bind engaged() at the admission points of the Qwen levers `38d86125161b` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/rtx` | Worktree | 87.83 MiB (índice Git) | `d18c6533ddcb` | KEEP | KEEP | 23 fuera de main y READY. all-on applied records for the Qwen CUDA engines: ple_a8, expert wide tile, expert turbo rows, commit async, spec prelaunch `d18c6533ddcb` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/s3a` | Worktree | 88.21 MiB (índice Git) | `7c23fe7fc68b` | KEEP | KEEP | 106 fuera de main y READY. Fix registry root test literal `7c23fe7fc68b`. 1 por árbol Git idéntico · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/s3b` | Worktree | 88.21 MiB (índice Git) | `4745e20ca635` | KEEP | KEEP | 122 fuera de main y READY. Gemma session tests: mask the measured durations of the shared timings `f0ccb31ddff9`. 1 por árbol Git idéntico · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/s3c` | Worktree | 88.20 MiB (índice Git) | `4b0345ce21be` | KEEP | KEEP | 103 fuera de main y READY. Merge Inkling CUDA cohort head through the EXACT screened lanes head `4b0345ce21be`. 1 por árbol Git idéntico · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-wt/s3d` | Worktree | 88.21 MiB (índice Git) | `12d19ea82ba1` | KEEP | KEEP | 85 fuera de main y READY. MiniMax legacy serve links the launcher's inspection bindings with the data directory resolver `12d19ea82ba1` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_c-wt/cut` | Worktree | 88.22 MiB (índice Git) | `093c9f093005` | KEEP | KEEP | 87 fuera de main y READY. Indexed attention state: reject a zero compression ratio or block width instead of dividing by it `678c9f89c3a8` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_c-wt/n8` | Worktree | 88.59 MiB (índice Git) | `c80477c114cd` | KEEP | KEEP | 164 fuera de main y READY. Merge the remote integ/next-8 head (staged-batch checkpoint aliasing fix) `c80477c114cd` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_c-wt/policy` | Worktree | 88.23 MiB (índice Git) | `c6d89a5378ab` | KEEP | KEEP | 94 fuera de main y READY. attn_core: replace the checkpoint switch with named numeric policy fields `c6d89a5378ab` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_c-wt/probes` | Worktree | 88.21 MiB (índice Git) | `f754188272da` | KEEP | KEEP | 86 fuera de main y READY. ERNIE: remove bring-up probes from the CLI and the shared homes `f754188272da` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_c-wt/tier02` | Worktree | 88.58 MiB (índice Git) | `f356ac68687c` | KEEP | KEEP | 130 fuera de main y READY. Qwen HIP: EXACT resolves the dense-a8 reference prefill; FP16 WMMA prefill and HC output WMMA belong to FAST and TURBO `f356ac68687c` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_g-mainsrc` | Worktree | 101.70 MiB | `61c25610c06d` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Estado Git pendiente. Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_i-mainwt` | Worktree | 102.86 MiB | `7ea3aae68fd7` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Estado Git pendiente. Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional |
| `D:/tmp/cluster-opus-spec/wave4/merge/graph_x-geometry` | Worktree | 86.05 MiB (índice Git) | `9ad20cea88e7` | KEEP | KEEP | 9 fuera de main y READY. Compare launch dimensions during constant evaluation `9ad20cea88e7` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/graph_x-packed` | Worktree | 86.04 MiB (índice Git) | `968e69a15b5b` | KEEP | KEEP | 3 fuera de main y READY. Resolve grouped projection form before binding its geometry `968e69a15b5b` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/graph_x-runner` | Worktree | 86.07 MiB (índice Git) | `60008a012898` | KEEP | KEEP | 5 fuera de main y READY. Dry bind fused and unfused decode schedules across head and expert forms `60008a012898` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/held-wt` | Worktree | 91.22 MiB (índice Git) | `6cb512777473` | KEEP | KEEP | 125 fuera de main y READY. Use portable host operations for SP expert decoding and fixtures `d46ae3e6af17`. 3 por patch-id, p. ej. `6cb512777473` → `530cb1dedc10` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ12-wt` | Worktree | 104.16 MiB | `4936ea051b54` | KEEP | KEEP | 200 fuera de main y READY. attn_core attend: packed read only inside the narrow-cache branch (equal-width machine code unchanged) `c7adfe75cdaf`. 1 por patch-id, p. ej. `f134ff068ec3` → `da0120b05051`. 1 por árbol Git idéntico |
| `D:/tmp/cluster-opus-spec/wave4/merge/n7merge-wt` | Worktree | 88.23 MiB (índice Git) | `a8f7a1ab4d4e` | KEEP | KEEP | 96 fuera de main y READY. Merge the remote Hy4 route fix into the review fixes `a8f7a1ab4d4e` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/num_x-gate` | Worktree | 86.32 MiB (índice Git) | `8acd6d826a2e` | KEEP | KEEP | 63 fuera de main y READY. Bound each null with a frozen qualification envelope `8acd6d826a2e` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/perf_x-alloc` | Worktree | 86.30 MiB (índice Git) | `dcd0a75aeda9` | KEEP | KEEP | 58 fuera de main y READY. Reuse cohort round buffers `dcd0a75aeda9` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/perf_x-slots` | Worktree | 86.30 MiB (índice Git) | `8b9858b313b4` | KEEP | KEEP | 58 fuera de main y READY. Build Qwen HTTP slots before admitting the next cohort `8b9858b313b4` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/perf_x-sync` | Worktree | 86.30 MiB (índice Git) | `faa2e8cb8218` | KEEP | KEEP | 58 fuera de main y READY. Stage HIP token and confidence replies in reusable host memory `faa2e8cb8218` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/review13-wt` | Worktree | 91.82 MiB (índice Git) | `499b9efe1b36` | KEEP | KEEP | 2 fuera de main y READY. Fix integration route agreement and shared transport regressions `499b9efe1b36` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/tier_x-guards` | Worktree | 86.04 MiB (índice Git) | `138ae1dfbc2c` | KEEP | KEEP | 4 fuera de main y READY. Require measured admission for strict profiles (TIER-04) `138ae1dfbc2c` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/tier_x-parity` | Worktree | 86.30 MiB (índice Git) | `d797cb8adba5` | KEEP | KEEP | 59 fuera de main y READY. Match explicit profile arguments across rank and serve `d797cb8adba5` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/tier_x-resolver` | Worktree | 86.29 MiB (índice Git) | `edd4d14dcb3f` | KEEP | KEEP | 62 fuera de main y READY. Share bundle member precedence (TIER-01.COMPOSITION) `edd4d14dcb3f` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/merge/toggles-wt` | Worktree | 91.89 MiB (índice Git) | `3172e3a971c5` | KEEP | KEEP | 3 fuera de main y READY. Resolve integration runtime toggles through shared startup policies `3172e3a971c5` |
| `D:/tmp/cluster-opus-spec/wave4/mmdev/fix00ct` | Worktree | 50.50 MiB (índice Git) | `e7037dac62f1` | KEEP | KEEP | 18 fuera de main y READY. minimax: gate slot-tail resource regressions against the OFF baseline `e7037dac62f1` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/mod_cds-repo` | Clon/raíz | 90.38 MiB (índice Git) | `f13c899a5d12` | KEEP | KEEP | 115 fuera de main y READY. Share CUDA Engram, routing, and packed row operations `f13c899a5d12` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/mod_cglm-repo` | Clon/raíz | 90.34 MiB (índice Git) | `b3d6251a119f` | KEEP | KEEP | 104 fuera de main y READY. Share the CUDA Trellis and GLM attention operations `b3d6251a119f` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/mod_cmq-repo` | Clon/raíz | 90.34 MiB (índice Git) | `b82968fca573` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/mod_hgem-repo` | Clon/raíz | 90.34 MiB (índice Git) | `44d2fac973c5` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/mod_hglm-repo` | Clon/raíz | 90.34 MiB (índice Git) | `349d8d4cf963` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/qf_b1-repo` | Clon/raíz | 90.41 MiB (índice Git) | `9a8b8a03f246` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/qf_c8-repo` | Clon/raíz | 90.40 MiB (índice Git) | `0bcc4b8346c3` | KEEP | KEEP | 118 fuera de main y READY. Plan recurrence and routed expert work once per round `0bcc4b8346c3` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/rec_x-ledger` | Worktree | 87.99 MiB (índice Git) | `4a2148cd6d07` | KEEP | KEEP | 1 fuera de main y READY. Add the best-on-record throughput ledger and regression gate `4a2148cd6d07` · Registro mutuo pendiente de validar |
| `D:/tmp/cluster-opus-spec/wave4/rec_x-repo` | Clon/raíz | 46.36 MiB | `b8a12969cc92` | KEEP | KEEP | 1 fuera de main y READY. Add the best-on-record throughput ledger and regression gate `4a2148cd6d07` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/sel_x-repo` | Clon/raíz | 89.01 MiB (índice Git) | `0f0b52b5db90` | KEEP | KEEP | 55 fuera de main y READY. spec: price warmed drafter windows and bound re-probes `0f0b52b5db90` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/sol-d-repo` | Clon/raíz | 88.60 MiB (índice Git) | `e7eacc0af7f7` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/spec_audit-repo` | Clon/raíz | 89.27 MiB (índice Git) | `23d74756d6b5` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/spec_deepseek-repo` | Clon/raíz | 89.52 MiB (índice Git) | `36b1076692d3` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/spec_doc-repo` | Clon/raíz | 89.52 MiB (índice Git) | `ca90f01a894e` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/spec_glm-repo` | Clon/raíz | 89.51 MiB (índice Git) | `7c9c0c0cd1f6` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/spec_hy4-repo` | Clon/raíz | 89.51 MiB (índice Git) | `dafab39b6258` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/spec_inkling-repo` | Clon/raíz | 89.52 MiB (índice Git) | `18df3851d718` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/spec_minimax-repo` | Clon/raíz | 89.52 MiB (índice Git) | `97a51f2b627c` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cluster-opus-spec/wave4/spec_qwen-repo` | Clon/raíz | 89.51 MiB (índice Git) | `c7595db58ed1` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/cohort-glmds-wt` | Worktree | 104.48 MiB | `b4f12251ec20` | KEEP | KEEP | 126 fuera de main y READY. Shared cohort pair: a proposal that runs no engine work and an empty propose round send no message; one greedy window rule (also drops the duplicate round-arm members of the decoder) `be35eb36e030`. 31 por patch-id, p. ej. `b4f12251ec20` → `29ca996b03ea`. 11 por árbol Git idéntico |
| `D:/tmp/cohort_mig6-gemma-wt` | Worktree | 101.77 MiB | `61c25610c06d` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Estado Git pendiente. Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional |
| `D:/tmp/cohort_mig6-glm-wsl` | Export | 197.58 MiB | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/cohort_one-wt` | Worktree | 104.48 MiB | `d4acc9eb2632` | KEEP | KEEP | 1 fuera de main y READY. serve: one shared slot-window contract for the FixedKvCohort decoders `d4acc9eb2632` |
| `D:/tmp/cw-k9g2-wt` | Export | 137.40 MiB (parcial) | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/D1251old` | Export | 92.94 MiB | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/D1251pre` | Export | 92.94 MiB | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/dcx_graph-wt` | Worktree | 106.29 MiB | `ab84a47d60e4` | KEEP | KEEP | 1 fuera de main y READY. Bind resident Inkling HIP decode and verify to shared graph replay `ab84a47d60e4`. 1 por patch-id, p. ej. `9debb4e40828` → `fa62d7900a12` |
| `D:/tmp/dcx_host-wt` | Worktree | 106.29 MiB | `64d0e4d9fefe` | KEEP | KEEP | 1 fuera de main y READY. Bind Qwen HIP plain decode to resident token feedback `64d0e4d9fefe`. 2 por patch-id, p. ej. `0e3e3d767d80` → `726d502b923d` |
| `D:/tmp/dcx_review-wt` | Worktree | 106.68 MiB | `65c01740421b` | KEEP | KEEP | 8 fuera de main y READY. Exercise Qwen graph pool planning for each KV format `65c01740421b`. 11 por patch-id, p. ej. `c0e47485ca76` → `d13d132ec277`. READY `d5890f9d34504ced0e510dd03b6f281fe742d1d8` (coord [48585](../../ds41-coord.md#L48585)) |
| `D:/tmp/dec-choke-wt` | Worktree | 106.16 MiB | `22bb22ceea6d` | KEEP | KEEP | 1 fuera de main y READY. bench/hip-hw: decode-choke tools (gpu_metrics sampler, per-token trace analysers, memory-kind and dispatch benches) `22bb22ceea6d` |
| `D:/tmp/dec_core-wt` | Worktree | 106.12 MiB | `e0bb4a66173d` | KEEP | KEEP | 7 fuera de main y READY. moe_core/r1: keep the tail staged after the dot; ids check uniform `e0bb4a66173d` |
| `D:/tmp/dec_glm-wt` | Worktree | 106.14 MiB | `b5e0d6c6c138` | KEEP | KEEP | 1 fuera de main y READY. glm: grouped prompt admission on the shared cohort (prefill_mtp_group) `b5e0d6c6c138` |
| `D:/tmp/dec_hy4-wt` | Worktree | 106.47 MiB | `4c6164d03df6` | KEEP | KEEP | 1 fuera de main y READY. hy4: the DFly2 device-chain id count no longer shadows the forward's ids (-Wshadow -Werror on HIP) `62a8239ea5f0`. 2 por patch-id, p. ej. `4c6164d03df6` → `d8eed7c0cf8e` |
| `D:/tmp/dec_qf2-wt` | Worktree | 106.12 MiB | `621c2248b628` | KEEP | KEEP | 1 fuera de main y READY. Qwen Flash HIP TURBO: qualified selection inside the resident pack (preset data) `cd2a010cafb9`. 2 por patch-id, p. ej. `621c2248b628` → `0db1cba1dc7f` |
| `D:/tmp/dec_table-wt` | Worktree | 106.48 MiB | `040e2ea20cdd` | KEEP | KEEP | 1 fuera de main y READY. docs(readme): single-request decode table for integration 16 `040e2ea20cdd` |
| `D:/tmp/dev14-nvfp4why-wt` | Worktree | 104.66 MiB | `94ca72a63c46` | KEEP | KEEP | 1 fuera de main y READY. Add opt-in E4M3 RNE KV shadows for dense decode `94ca72a63c46`. 3 por patch-id, p. ej. `a5cd8f28e3de` → `e3399d7b8d3c` |
| `D:/tmp/dev14n-wt` | Worktree | 105.30 MiB | `8911746c44eb` | KEEP | KEEP | 3 fuera de main y READY. Plan aligned Gemma prompt pieces in the shared core `7e60c90a4459`. 17 por patch-id, p. ej. `dd25b309e655` → `2b77a821ac7a` |
| `D:/tmp/dflt_audit-wt` | Gitdir ausente | 107.43 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/dflt_audit.git/worktrees/dflt_audit-wt · Sin worktree retirable y verificable |
| `D:/tmp/disagg-wt` | Worktree | 106.14 MiB | `ecc627594f6b` | KEEP | KEEP | 1 fuera de main y READY. profile: choose the multi-device placement per prompt from measured costs `ecc627594f6b` |
| `D:/tmp/dlss5-visual-enhancer-audit` | Clon/raíz | 344.00 KiB | `824bb765d500` | KEEP | KEEP | Historia independiente de Strix. Add files via upload 2e749632d739 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/docs14-wt` | Worktree | 164.00 KiB | `e3d708c56f2f` | KEEP | KEEP | 2 fuera de main y READY. docs: describe opt-in looped depth and SCL `762664d3bbe9`. 2 por patch-id, p. ej. `e3d708c56f2f` → `0c0b822bce65` |
| `D:/tmp/drafter_fix-wt` | Worktree | 106.29 MiB | `98909b17a637` | KEEP | KEEP | 3 fuera de main y READY. spec/dflash: DFlash 2 emits the selector's pick confidence `98909b17a637` |
| `D:/tmp/drf_dflash-wt` | Worktree | 86.95 MiB | `8ec67a2f07c6` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado. 7134 entradas locales o ignoradas (`D  .gitattributes`, `D  .github/workflows/backend-intel.yml`) |
| `D:/tmp/drf_dspark-host-wt` | Worktree | 2.75 MiB | `8ec67a2f07c6` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · 4 entradas locales o ignoradas (` M src/inkling2/inkling2_mini_resident_decoder.hpp`, ` M src/inkling2/inkling2_mini_resident_dspark.hpp`) |
| `D:/tmp/drf_dspark-wt` | Worktree | 82.73 MiB | `8ec67a2f07c6` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado. 7134 entradas locales o ignoradas (`D  .gitattributes`, `D  .github/workflows/backend-intel.yml`) |
| `D:/tmp/drf_verify-wt` | Worktree | 106.29 MiB | `3dc8b0c1f36d` | KEEP | KEEP | 1 fuera de main y READY. Commit the reachable greedy verification prefix `3dc8b0c1f36d` |
| `D:/tmp/drop_dsglm-local` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/drop_dsglm-wt` | Worktree | 62.35 MiB | `f8fbe1097501` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado. 6878 entradas locales o ignoradas (`D  .gitattributes`, `D  .github/workflows/backend-intel.yml`) |
| `D:/tmp/drop_mm-wt` | Worktree | 614.65 MiB (parcial) | `731952fd5c95` | KEEP | KEEP | 1 fuera de main y READY. MiniMax serve: one slot keeps the private lead (cohort route default from two slots) `731952fd5c95` |
| `D:/tmp/drop_qflash-wt` | Worktree | 1.84 MiB | `f8fbe1097501` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado. 6862 entradas locales o ignoradas (`D  .gitattributes`, `D  .github/workflows/backend-intel.yml`) |
| `D:/tmp/ds-bench` | Clon/raíz | 7.80 MiB | `4fce94573e57` | KEEP | KEEP | Historia independiente de Strix. ds-vram-bench: DirectStorage -> D3D12 shared buffer -> CUDA microbench (compile-only) 4fce94573e57 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/ds-cohort-wt` | Worktree | 104.48 MiB | `653fd5e0f0f4` | KEEP | KEEP | 1 fuera de main y READY. Shared cohort pair: a proposal that runs no engine work and an empty propose round send no message; one greedy window rule (also drops the duplicate round-arm members of the decoder) `20e340649bb5`. 3 por patch-id, p. ej. `653fd5e0f0f4` → `d24fde5e1b59` |
| `D:/tmp/ds_par-wt-scripts` | Export | 90.79 MiB | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/dsglm_below-wt` | Worktree | 104.48 MiB | `3c8b5dae3e70` | KEEP | KEEP | 1 fuera de main y READY. Shared cohort round arms: the one-lane round is selected where the engine says so (MiniMax) `3c8b5dae3e70` |
| `D:/tmp/dx_draftq-wt` | Worktree | 106.30 MiB | `62111f6993d0` | KEEP | KEEP | 2 fuera de main y READY. Bind DSpark projections to shared decode GEMV `62111f6993d0` |
| `D:/tmp/dx_fastdef-wt` | Worktree | 106.29 MiB | `88d945acbc04` | KEEP | KEEP | 1 fuera de main y READY. Bind Inkling FAST SP4 to its governed pack in CLI and HTTP `88d945acbc04` |
| `D:/tmp/dx_moegemv-wt` | Worktree | 106.29 MiB | `4e0c59846081` | KEEP | KEEP | 1 fuera de main y READY. moe_core: stage Trellis decode down inputs with 128-bit transfers `4e0c59846081`. 1 por patch-id, p. ej. `571db9a3d9aa` → `14f4a13c3af2` |
| `D:/tmp/dx_moegemv2-wt` | Worktree | 106.29 MiB | `4e0c59846081` | KEEP | KEEP | 1 fuera de main y READY. moe_core: stage Trellis decode down inputs with 128-bit transfers `4e0c59846081`. 1 por patch-id, p. ej. `571db9a3d9aa` → `14f4a13c3af2` |
| `D:/tmp/e4b-steptiming-wt` | Worktree | 104.50 MiB | `7067c2046f4f` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Estado Git pendiente. Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional. Ref local fuera de la prueba de commits `0115f3dcb17a`. Operación Git en curso |
| `D:/tmp/ernie-tp-sink` | Worktree | 106.48 MiB | `014830cb04a2` | KEEP | KEEP | 1 fuera de main y READY. attn_core: sink attend on the shared row-share plan (packed rows, key lists) `a4b9a9272fdc`. 2 por patch-id, p. ej. `a8f0f0587bb5` → `aa811f40cbe8` |
| `D:/tmp/ernie-tp-wt` | Worktree | 106.50 MiB | `938c08fdd1c1` | KEEP | KEEP | 1 fuera de main y READY. ernie: describe the decode pass as shared split stages `ea20c45b794b`. 2 por patch-id, p. ej. `938c08fdd1c1` → `0581e5389515` |
| `D:/tmp/ernie-tp2-wt` | Worktree | 106.55 MiB | `7e7883409450` | KEEP | KEEP | 7 fuera de main y READY. ernie: describe the decode pass as shared split stages `23b576febec2`. 4 por patch-id, p. ej. `094328509f44` → `0581e5389515`. READY `7e78834094506cbf916976c687b53fbd1a35a2a1`, `39f1478e3fc81c78ff8bb8efcfd4152e9cc61d2e` (coord [48409](../../ds41-coord.md#L48409)) |
| `D:/tmp/ernie15-wt` | Worktree | 106.35 MiB | `0b67f61fdf9a` | KEEP | KEEP | 2 fuera de main y READY. pair: shared two-stage lane overlap for layer-split cohorts `64d740a27531`. 5 por patch-id, p. ej. `ca2596dadec7` → `15d3cb558925` |
| `D:/tmp/ernie_gap-wt` | Worktree | 106.48 MiB | `79e8dac05af1` | KEEP | KEEP | 1 fuera de main y READY. attn_core: sink attend on the shared row-share plan (packed rows, key lists) `a4b9a9272fdc`. 1 por patch-id, p. ej. `79e8dac05af1` → `796e7bfabb37` |
| `D:/tmp/erniecore-mirror` | Clon/raíz | 82.06 MiB | `7962082524f0` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/erniecore-wt` | Worktree | 106.28 MiB | `6630094a32d4` | KEEP | KEEP | 1 fuera de main y READY. Bind ERNIE pair and serve to the shared profile resolver `6630094a32d4` |
| `D:/tmp/ext-fix` | Clon/raíz | 136.59 MiB | `22cdc0592c1e` | KEEP | KEEP | Historia independiente de Strix. bootstrap offline Strix Halo engine lab c83e10b3dd66 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/fast_rest-wt` | Worktree | 104.47 MiB | `0ed37ca79030` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Estado Git pendiente. Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional |
| `D:/tmp/fix15-nemo` | Worktree | 106.11 MiB | `9b99ae0f7d69` | KEEP | KEEP | 1 fuera de main y READY. gemma4 coordinator: a last_committed drafter asks prompt chunks with rows still to come for no hidden row (the one-row tail ran once per chunk, ~27 ms each) `9b99ae0f7d69` |
| `D:/tmp/fix15b-wt` | Worktree | 106.46 MiB | `e6a735808d32` | KEEP | KEEP | 5 fuera de main y READY. Fix -Werror in the integ16 fold: unused GLM MTP slot alias, Hy4 DFly2 id-count shadowing a field `e6a735808d32`. 3 por patch-id, p. ej. `b20071c139b6` → `e3afe85f9dd9` |
| `D:/tmp/fx-inkserve-git` | Clon/raíz | 36.25 MiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/fx-inkserve-wt` | Worktree | 94.47 MiB (índice Git) | `f692bf2366db` | KEEP-UNTIL-MERGE | KEEP | READY `9c4bd52c79826ceebea9954505f4b58b8569885a`, `654e6f22db0b6924afbb1b570d5090825233d60d` (coord [48460](../../ds41-coord.md#L48460)) · CLAIM de fx_inkserve para geometría de serve |
| `D:/tmp/fx_cuda-inkling-fix-wt` | Worktree | 4.00 KiB | `b8ead6696c62` | KEEP | KEEP | 1 fuera de main y READY. Keep the CUDA Inkling device binding addressable under GCC `cc6e15e8a268`. READY `b8ead6696c6250b103d4e46acec60bd2a8aeef7f`, `042f27ebb3405d65f399762e831109e0ee5a1688`, `0598c4fb2be1f5feaa28b30f8ff6498885ec73f7`, `0819e6e18645c312facd17023da02f6c0e1dd0ec`, `0886ae8de9fb1b8e820423ec38dda88187fb2a16`, `08ef1938a20681d79457b1d281f82f39467926fb`, `0cb28a544be539bd5946900fb776e6faea3d5907`, `0d1753d4615d7cf21ec074b0bcfe6ae3053cbbfb` y 80 más en el índice (coord [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605), [48622](../../ds41-coord.md#L48622)) |
| `D:/tmp/fx_docs-wt` | Worktree | 200.00 KiB | `5849ec6c8496` | KEEP | KEEP | Commit o padre inaccesible 1e78c34735fba92648842a7c907a79e96d5c38f1 |
| `D:/tmp/fx_ernmtp-wt` | Worktree | 94.50 MiB (índice Git) | `86ff38c1f9ba` | KEEP-UNTIL-MERGE | KEEP | READY `86ff38c1f9baac385df62fdaea7141629d0b215e`, `b584d8181c7ed9851b729aa7a90ba33ff786444a`, `c8a7934f116fbe9a1982e621d668ba22ac93ca32`, `dfdbc0c575698542c87daa203ec7676f0b09dd49` (coord [48631](../../ds41-coord.md#L48631), [48694](../../ds41-coord.md#L48694)) · Carril de fx_ernmtp para ERNIE MTP. Registro mutuo pendiente de validar |
| `D:/tmp/fx_folds-wt` | Gitdir ausente | 108.64 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/fx_folds-active.git · Sin worktree retirable y verificable |
| `D:/tmp/fx_hipfull-wt` | Clon/raíz | 108.87 MiB | `e2480b17add8` | KEEP-UNTIL-MERGE | KEEP | READY `e2480b17add88e4fa967a2dfc95ea621d06aa074`, `1b11c393c61fe81e1f38be36523bd5a130f2f2cf`, `4eb4ea10472b4b691a8105f124cc844749b44c2e`, `4f008ff1807f9e752d1b36d62b10dc285bf9136b`, `98cb922840db958b65f192a0dc38a37e898f5128`, `c16197f06606fb58f93304db63aaa2ea42b0953f`, `d5890f9d34504ced0e510dd03b6f281fe742d1d8`, `e2f2ab69139c95915b8a6ca048717dfa92d74de6` (coord [48585](../../ds41-coord.md#L48585)) · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/fx_widecopy-wt` | Worktree | 94.47 MiB (índice Git) | `bf1224d3284f` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado. Estado Git pendiente. El reflog cambió durante el inventario |
| `D:/tmp/g_o070-wt` | Worktree | 15.39 MiB | `41b6c6bb141d` | DELETE-OK | KEEP | 1 por patch-id, p. ej. `41b6c6bb141d` → `eedcafbbd917` · Worktree bloqueado |
| `D:/tmp/g_o254-wt` | Worktree | 106.14 MiB | `96c6deac4106` | KEEP | KEEP | 2 fuera de main y READY. Add a scoped production override for Trellis WMMA tiles `96c6deac4106` |
| `D:/tmp/glm-long-wt` | Worktree | 106.46 MiB | `556fd2948ccf` | KEEP | KEEP | 1 fuera de main y READY. GLM pair: FAST prefill band 8,193..32,768 for the WMMA bundle `556fd2948ccf` |
| `D:/tmp/glm-promote-wt` | Worktree | 106.47 MiB | `c7ed70272507` | KEEP | KEEP | 2 fuera de main y READY. Promotion manifest: accept an engine's ARCH/NAME ladder device class `c7ed70272507` |
| `D:/tmp/glm_bind-wt` | Worktree | 96.90 MiB | `e80e54d9ba01` | KEEP | KEEP | 180 fuera de main y READY. docs: glm-pf-wmma-x FAST default device receipts (CLI 8K x1.50, served 889 tok/s, identity) `e80e54d9ba01` · Registro mutuo pendiente de validar |
| `D:/tmp/glmpf-delivery-wt` | Worktree | 712.00 KiB | `de592c28f610` | KEEP | KEEP | 1 fuera de main y READY. glm: group TP2 prefill MoE and cohort MTP catch-up `de592c28f610` |
| `D:/tmp/gpud-opus-wt` | Worktree | 106.11 MiB | `922cfe1a53a0` | KEEP | KEEP | 1 fuera de main y READY. dist: default usb4gpu route keeps messages above 1 MB on the host path up to the host capacity `ce629ec23341`. 1 por patch-id, p. ej. `922cfe1a53a0` → `5d10e5f4d8fd` |
| `D:/tmp/gpud-wait-wt` | Worktree | 106.47 MiB | `3e7eccd59c6d` | KEEP | KEEP | 1 fuera de main y READY. dist: default usb4gpu route keeps messages above 1 MB on the host path up to the host capacity `bd66602113d7`. 2 por patch-id, p. ej. `3e7eccd59c6d` → `bbcecb2040eb` |
| `D:/tmp/hy4_dec2-wt` | Worktree | 106.48 MiB | `1f81b0965dfa` | KEEP | KEEP | 11 fuera de main y READY. hy4: FAST decode_q6 lever (lossy 6-bit Q6P32 copies of the Q8_0 decode projections) `c00499e36870`. READY `64eac6943bf55f119bdad02d82bc0b3e2fd7ba33` (coord [48605](../../ds41-coord.md#L48605)) |
| `D:/tmp/hy4dec-wt` | Gitdir ausente | 106.30 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/hy4dec-git.v4ccwS/worktrees/hy4dec-wt · Sin worktree retirable y verificable |
| `D:/tmp/i14c-mixed` | Worktree | 105.51 MiB | `dc9fc7642514` | KEEP | KEEP | 1 fuera de main y READY. Mixed cohort program, mixed-row pricing: opt-in (STRIX_INKLING_MIXED_PROGRAM=1, STRIX_SERVE_MIXED_ROW_COST=1; default off, eager pass unchanged); mixed screened head read through envcfg; host test of the defaults `8a738a0f752a`. 13 por patch-id, p. ej. `dc9fc7642514` → `4569952e2927` |
| `D:/tmp/i14c-spec` | Worktree | 105.50 MiB | `6ac315a50d2b` | KEEP | KEEP | 2 fuera de main y READY. refactor(spec): group model bindings and qualification tools `6ac315a50d2b` |
| `D:/tmp/ink-beat-wt` | Worktree | 106.12 MiB | `3152de59d991` | KEEP | KEEP | 11 fuera de main y READY. Revert the one-row R1 tail-ahead entry and its bench arms (measured negative, no-model bench ink_beat2-b2) `3152de59d991`. 4 por patch-id, p. ej. `b6f92b60509a` → `a91e23d42519` |
| `D:/tmp/ink-dspark-wt` | Gitdir ausente | 105.03 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/ink_dspark_local.git/worktrees/ink-dspark-wt · Sin worktree retirable y verificable |
| `D:/tmp/ink-fuse-wt` | Worktree | 105.05 MiB | `1c97d8bab961` | KEEP | KEEP | 5 fuera de main y READY. Inkling 2 Mini HIP: attention output, round, post convolution and residual add as one launch `bd8ae4d4442b`. 12 por patch-id, p. ej. `1c97d8bab961` → `b75098a43f10` |
| `D:/tmp/ink_cuda4-bwt` | Worktree | 97.92 MiB | `b17d579fee11` | KEEP | KEEP | 88 fuera de main y READY. Inkling 2 Mini CUDA server: slot 0 binds the command line's verify window tape, so served windows replay their programs and partial commits copy `b17d579fee11`. 1 por árbol Git idéntico |
| `D:/tmp/ink_cuda9-bind` | Worktree | 97.91 MiB | `d18b48f28a58` | KEEP | KEEP | 18 fuera de main y READY. Inkling 2 Mini CUDA: sampled CLI rows on the device `ed496f56366b` |
| `D:/tmp/ink_dec-step-wt` | Worktree | 0 B | `2fa0f97986bd` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · 6874 entradas locales o ignoradas (`D  .gitattributes`, `D  .github/workflows/backend-intel.yml`) |
| `D:/tmp/ink_dec-wt` | Worktree | 92.27 MiB (índice Git) | `e8ff5df00146` | KEEP | KEEP | 1 fuera de main y READY. Bind Inkling HIP to the shared QKV decode projection group `86338972a52b`. 2 por patch-id, p. ej. `e8ff5df00146` → `447114dd0940` |
| `D:/tmp/ink_df2-wt` | Worktree | 99.98 MiB | `bf25c9b11049` | KEEP | KEEP | 14 fuera de main y READY. Inkling 2 Mini: DFlash 2 is the default drafter of the CLI resident route when its directory is beside the checkpoint `bf25c9b11049` |
| `D:/tmp/ink_fuse2-wt` | Worktree | 94.32 MiB (índice Git) | `4c0dbcd35e3c` | KEEP | KEEP | 6 fuera de main y READY. DIAGNOSTIC probe: signed clock type `d8727b157247`. 2 por árbol Git idéntico |
| `D:/tmp/ink_hw-wt` | Worktree | 92.30 MiB (índice Git) | `2b34d0139116` | KEEP | KEEP | 1 fuera de main y READY. Prototype shared gfx1151 texture, copy queue and MoE dispatch paths `2b34d0139116` |
| `D:/tmp/ink_plain-wt` | Worktree | 94.28 MiB (índice Git) | `d9cfafaf2a7d` | KEEP | KEEP | 2 fuera de main y READY. microscaled_r1: paired one-row down NVFP4 launch bound counts whole 16-wave CTAs (12 waves/EU = 128 VGPRs = 3 CTAs per WGP; registers only, same bits) `b9aff42aecc8`. 2 por árbol Git idéntico |
| `D:/tmp/ink_rtx-wt` | Worktree | 90.51 MiB (índice Git) | `be2c67d20c4c` | KEEP | KEEP | 203 fuera de main y READY. inkling2: W4A4 class r2 is the CUDA FAST prefill default inside the sealed promotion inkling2-mini-cuda-w4a4-r2-prefill-fast (held-out gate v2 prefill PASS, ABBA x1.160 at 8,217 / x1.152 at 32,793 prompt tokens) `be2c67d20c4c` |
| `D:/tmp/ink_rtx_on-wt2` | Worktree | 85.59 MiB (índice Git) | `5ac56e9039cd` | KEEP | KEEP | 346 fuera de main y READY. Merge PR head 2019eacec5 into ink_cuda2/served-cli-route (HIP tall-chunk fallback beside the CUDA served route) `5ac56e9039cd` |
| `D:/tmp/ink_sel-wt` | Worktree | 94.45 MiB (índice Git) | `bf1224d3284f` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Carril activo de ink_sel. Registro mutuo pendiente de validar |
| `D:/tmp/ink_srv-wt` | Gitdir ausente | 104.97 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/ink-srv-metadata/worktrees/ink_srv-wt · Sin worktree retirable y verificable |
| `D:/tmp/int4fast-wt` | Gitdir ausente | 19.46 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/int4fast-git.OPfipR/worktrees/int4fast-wt · Sin worktree retirable y verificable |
| `D:/tmp/integ14-wt` | Worktree | 94.23 MiB (índice Git) | `7c87531fe49f` | KEEP | KEEP | 1 fuera de main y READY. port ink_beat e728429896: optimizations.json Inkling drafter selector row names the sibling drafter form `f600d6fe38af`. 52 por patch-id, p. ej. `63796c38c692` → `10f816e6ff0e`. 11 por árbol Git idéntico |
| `D:/tmp/integ14b-wt` | Worktree | 94.23 MiB (índice Git) | `7c87531fe49f` | KEEP | KEEP | 1 fuera de main y READY. port ink_beat e728429896: optimizations.json Inkling drafter selector row names the sibling drafter form `f600d6fe38af`. 8 por patch-id, p. ej. `cd8b87f65503` → `a8ed33332a47` |
| `D:/tmp/integ16-p-sp4` | Worktree | 93.35 MiB (índice Git) | `9e72691c7d86` | KEEP | KEEP | 1 fuera de main y READY. port lowbit5/mm-sp4 af52f23dfe + sp_all/mm-sp4 8313df25b0: MiniMax decode attention and head on shared SP4 rows (STRIX_MM_DECODE_SP4, opt-in) `9e72691c7d86`. 1 por patch-id, p. ej. `d80c4e665b5c` → `fd731847cdfb` |
| `D:/tmp/integ16-wt` | Worktree | 93.60 MiB (índice Git) | `697e0a929634` | KEEP | KEEP | 1 fuera de main y READY. port ink_beat e728429896: optimizations.json Inkling drafter selector row names the sibling drafter form `f600d6fe38af`. 3 por árbol Git idéntico |
| `D:/tmp/integ17-wt` | Worktree | 95.73 MiB (índice Git) | `1e3aa22ce6e4` | KEEP | KEEP | 37 fuera de main y READY. Qwen HIP TURBO decode_q6p: qualified cell so the model preset runs it (provisional cells are preset-excluded) `ab302ec5a2f9`. 9 por patch-id, p. ej. `a0a8b8434187` → `6aa6746d09fb`. 13 por árbol Git idéntico. READY `711bbeb9ba0582021d84e0dac621e2cb5062f520`, `042f27ebb3405d65f399762e831109e0ee5a1688`, `0598c4fb2be1f5feaa28b30f8ff6498885ec73f7`, `0819e6e18645c312facd17023da02f6c0e1dd0ec`, `0886ae8de9fb1b8e820423ec38dda88187fb2a16`, `08ef1938a20681d79457b1d281f82f39467926fb`, `0cb28a544be539bd5946900fb776e6faea3d5907`, `0d1753d4615d7cf21ec074b0bcfe6ae3053cbbfb` y 135 más en el índice (coord [48585](../../ds41-coord.md#L48585), [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605), [48622](../../ds41-coord.md#L48622), [48625](../../ds41-coord.md#L48625)) · CLAIM de integ19d para integ/next-20 |
| `D:/tmp/iq2xs-fast` | Worktree | 53.99 MiB (índice Git) | `48abb307af77` | KEEP | KEEP | 22 fuera de main y READY. Qwen IQ2 mixed route: Q6_K head exempt from Q8 organization check; Q6 head launcher validates modes as virtual (device-verified ON start, 23.5 tok/s, ids == exact) `48abb307af77` · Registro mutuo pendiente de validar |
| `D:/tmp/kvall-wt` | Worktree | 93.47 MiB (índice Git) | `bc9f0f459037` | KEEP | KEEP | 1 fuera de main y READY. kv forms: --kv on Hy4, ERNIE and Inkling (HIP + CUDA) binds through the shared registry: native BF16 accepted with the strix-kv receipt, other forms refused with their table state (contract-only / K=V latent) `bc9f0f459037`. 1 por patch-id, p. ej. `27a152501ca4` → `4130741497c0` |
| `D:/tmp/lb_dense-wt` | Worktree | 93.45 MiB (índice Git) | `62e635e6353f` | KEEP | KEEP | 1 fuera de main y READY. Connect shared HIP low-bit prefill to Gemma 4 E4B `62e635e6353f`. READY `c3e05c0f745d130ac71ebfa55bde0f788daab83b` (coord [48574](../../ds41-coord.md#L48574)) |
| `D:/tmp/lb_ink-wt` | Worktree | 93.48 MiB (índice Git) | `34eb7e1b232f` | KEEP | KEEP | 3 fuera de main y READY. inkling2: opt into integer dense and expert projections by phase `0a43e5b6f3b6`. READY `bf3f482f5e6c3611209afe8efed72976ffd45feb`, `388abea4df013ae56af25291d1f09cc6aced6dd6` (coord [48574](../../ds41-coord.md#L48574)) |
| `D:/tmp/lb_moe-wt` | Worktree | 93.46 MiB (índice Git) | `95faf74bee8e` | KEEP | KEEP | 2 fuera de main y READY. models: expose opt-in HIP low-bit expert prefill pilots `95faf74bee8e`. READY `5c3c7c2f705978340e33cda9701c22456cef4353` (coord [48574](../../ds41-coord.md#L48574)) |
| `D:/tmp/lb_qwen-wt` | Worktree | 93.46 MiB (índice Git) | `ce22327c89ab` | KEEP | KEEP | 1 fuera de main y READY. Bind Qwen prefill to allocated low-bit projections and experts `0bd962cbe632`. READY `6901600b8156afa04b589e0eaaf400509355d321`, `91656a742dda11dd38fc66bb4f3dfe29b9fbdd97` (coord [48574](../../ds41-coord.md#L48574)) |
| `D:/tmp/llama-hess-g4` | Worktree | 170.13 MiB (índice Git) | `9d1878a4354e` | KEEP | KEEP | Commit o padre inaccesible c0fd78626405c6d9b934efef0ec7291fcc20e3d6 · Registro mutuo pendiente de validar |
| `D:/tmp/loop-core-base` | Worktree | 91.21 MiB (índice Git) | `4936ea051b54` | KEEP | KEEP | 123 fuera de main y READY. attn_core attend: the packed narrow-cache read keeps one dot and one update per kernel `4936ea051b54`. 1 por patch-id, p. ej. `f134ff068ec3` → `da0120b05051` |
| `D:/tmp/lv_nemo-wt` | Worktree | 22.11 MiB | `bfc66c472d1c` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/lv_pair-git` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/lv_pair-wt` | Gitdir ausente | 47.54 MiB | `bfc66c472d1c` | KEEP | KEEP | Gitdir inaccesible: /mnt/d/tmp/lv_pair-meta.git/.git/worktrees/lv_pair-wt · Sin worktree retirable y verificable |
| `D:/tmp/lv_qf-regime-wt` | Worktree | 6.49 MiB | `bfc66c472d1c` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/maya4` | Clon/raíz | 46.49 MiB (índice Git) | `8621f7a71798` | KEEP | KEEP | Commit o padre inaccesible b94be5d721083598bd72e9c244ac3e8fe9a3f032 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/merge14c-wt` | Worktree | 91.68 MiB (índice Git) | `9d408592e8d1` | KEEP | KEEP | 4 fuera de main y READY. Share slot-to-rank draft ownership `9d408592e8d1`. 4 por patch-id, p. ej. `043fae465aac` → `1128e7905017` |
| `D:/tmp/mg-1169` | Clon/raíz | 82.81 MiB (índice Git) | `8af86da0029b` | KEEP | KEEP | Historia independiente de Strix. bootstrap offline Strix Halo engine lab c83e10b3dd66 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/mg-1219` | Clon/raíz | 83.24 MiB (índice Git) | `fed682d88435` | KEEP | KEEP | Historia independiente de Strix. bootstrap offline Strix Halo engine lab c83e10b3dd66 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/minimax_h3_skills_audit_20260811` | Clon/raíz | 562.73 KiB (índice Git) | `fa6891ff7cda` | KEEP | KEEP | Historia independiente de Strix. Initial MiniMax H3 repository 3834811bb92e · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/minimax_music3_official_audit_20260813` | Clon/raíz | 4.20 MiB (índice Git) | `91410fb657c0` | KEEP | KEEP | Commit o padre inaccesible 3451f51c2f2dcf11d9bd94373cb702c7d33e2f4d · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/minimax_official_skills_audit_20260813` | Clon/raíz | 43.32 KiB (índice Git) | `60aaae52bb2a` | KEEP | KEEP | Commit o padre inaccesible 402078747a8e8c1a7beae487e9e2c50c5e9df07e · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/mixed-graph-wt` | Worktree | 91.56 MiB (índice Git) | `8e2d928d63ca` | KEEP | KEEP | 150 fuera de main y READY. serve: a new sequence on a FixedKvCohort slot restarts its generation record (a second decoder over one backend numbered from 1 again: stale-generation refusal); tests: one round-arms test (merge duplicate removed) `8e2d928d63ca`. 13 por patch-id, p. ej. `69a1fda79ef4` → `8040685181c5` |
| `D:/tmp/mixed-kernel-wt` | Worktree | 91.59 MiB (índice Git) | `4c5512db3a8a` | KEEP | KEEP | 145 fuera de main y READY. serve: a new sequence on a FixedKvCohort slot restarts its generation record (a second decoder over one backend numbered from 1 again: stale-generation refusal); tests: one round-arms test (merge duplicate removed) `8e2d928d63ca`. 14 por patch-id, p. ej. `d19248522327` → `995804b6c2d5` |
| `D:/tmp/mixed_taps-wt` | Worktree | 747.97 KiB (índice Git) | `4da665b59c7c` | KEEP | KEEP | 147 fuera de main y READY. Price mixed draft rows apart from plain cohort rounds `4da665b59c7c`. 14 por patch-id, p. ej. `4c5512db3a8a` → `28011201b332` |
| `D:/tmp/moe_group-wt` | Gitdir ausente | 1.27 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/moe_group-git.5wII1T/worktrees/moe_group-wt · Sin worktree retirable y verificable |
| `D:/tmp/mr_routes-wt` | Worktree | 94.36 MiB (índice Git) | `22a335a39c6c` | KEEP | KEEP | 1 fuera de main y READY. Share packed layer decode planning and one-shot serve CLI `0cd5f434b9b1`. READY `22a335a39c6c52fc6983fd7e8ca7d308449370cc`, `28ae3764453cf28332a1dab206ea02a058ae0221`, `657dae0eb7976f967c87a30cd53b42b1dd1e3383`, `a7274d68d9f3d5b1e6121c60320b62f1510dea3c`, `ba7662782787842044da2f39126d21b3989e5a96` (coord [48460](../../ds41-coord.md#L48460), [48605](../../ds41-coord.md#L48605)) |
| `D:/tmp/nemo_ab-wt` | Worktree | 91.82 MiB (índice Git) | `6d46f2900639` | KEEP | KEEP | 1 fuera de main y READY. gemma4 prefill: drafter-read last row takes the LAST_KV tail on FAST routes `3540756f2cb2`. 2 por patch-id, p. ej. `6d46f2900639` → `bd193608266c` |
| `D:/tmp/node-why-wt` | Worktree | 91.82 MiB (índice Git) | `7ddcce32e58a` | KEEP | KEEP | 1 fuera de main y READY. prefill liveness: advisory head row (MTP drafter hidden) narrows on row-dependent kernels `7ddcce32e58a` |
| `D:/tmp/nvfp4why-partial-checkout` | Worktree | 789.48 KiB (índice Git) | `a28b66a4e727` | KEEP | KEEP | 2 fuera de main y READY. Respect decode row limit in the CUDA KV shadow fixture `a28b66a4e727`. 3 por patch-id, p. ej. `a5cd8f28e3de` → `e3399d7b8d3c` · Registro mutuo pendiente de validar |
| `D:/tmp/nvfp4why-wt` | Worktree | 789.48 KiB (índice Git) | `a28b66a4e727` | KEEP | KEEP | 2 fuera de main y READY. Respect decode row limit in the CUDA KV shadow fixture `a28b66a4e727`. 3 por patch-id, p. ej. `a5cd8f28e3de` → `e3399d7b8d3c` |
| `D:/tmp/pair-balance-wt` | Worktree | 93.61 MiB (índice Git) | `0be7cecc5bfd` | KEEP | KEEP | 1 fuera de main y READY. dist: default usb4gpu route keeps messages above 1 MB on the host path up to the host capacity `bd66602113d7`. 3 por patch-id, p. ej. `0be7cecc5bfd` → `95c1fc82cae1` |
| `D:/tmp/pair_dense-wt` | Worktree | 93.63 MiB (índice Git) | `32002058e601` | KEEP | KEEP | 2 fuera de main y READY. Bind the Gemma 4 pair route to staged deployments, served and CLI `d59703450b85`. 2 por patch-id, p. ej. `32002058e601` → `b4f84b5be938` |
| `D:/tmp/pair_ink-wt` | Worktree | 93.66 MiB (índice Git) | `50bac8809f9c` | KEEP | KEEP | 5 fuera de main y READY. inkling2: pair prefill on a visit cut, decode on one rank `5a2e8f0b8900`. 2 por patch-id, p. ej. `2876e9cbb537` → `264056d816e9`. READY `50bac8809f9c1a36e20d327ebd68de671505df51`, `401c91e97b7b8a9c8b13205f921005b8e262d282`, `84f56224b7b2c4e56d2fbb92470ea7cf74cc71fe`, `afb2afe49a8adef222045ed8544835e8377b90ba`, `b7761ebebcd98dd89efe57540df2ed0323d93ec5`, `cba87c8f03f4d97c38895c449838f8b2d911410c` (coord [48474](../../ds41-coord.md#L48474), [48605](../../ds41-coord.md#L48605)) |
| `D:/tmp/pf_int-wt` | Worktree | 93.46 MiB (índice Git) | `77f2dbb09e8b` | KEEP | KEEP | 2 fuera de main y READY. tests: the selections golden holds the default cells of the Inkling 2 Mini dense A4W4 lever (FAST builtin 0, TURBO pending 0 outside its ladder rows); no other selection moves `77f2dbb09e8b` |
| `D:/tmp/pf_int2-wt` | Worktree | 94.33 MiB (índice Git) | `24c05634f70a` | KEEP | KEEP | 2 fuera de main y READY. inkling2: TURBO prefill runs the prompt-side attention projections on the A4W4 projection trait inside its measured prompt sizes `931a4d9942a3`. 2 por patch-id, p. ej. `7175a6f43367` → `61355c8105b4`. READY `24c05634f70abc338d834f7999b56a4146c59e65`, `20b6202613b54a18d7e7996a9ae4ffc639294d49`, `2533ab2fce734896c43af0360447e00461a2c432`, `388abea4df013ae56af25291d1f09cc6aced6dd6`, `5c3c7c2f705978340e33cda9701c22456cef4353`, `64c30071f1fce32c1b08ea19950a2235cede0e27`, `67ec657af56c5fe6289474eecc3f2fdd7830fa50`, `6901600b8156afa04b589e0eaaf400509355d321` y 8 más en el índice (coord [48470](../../ds41-coord.md#L48470), [48574](../../ds41-coord.md#L48574)) |
| `D:/tmp/pr1356-wt` | Worktree | 94.48 MiB (índice Git) | `39408ba5fe14` | KEEP | KEEP | 6 fuera de main y READY. test(qwen): link and register the reply retention host fixture `39408ba5fe14` · Actualización de un carril activo durante el inventario. Worktree bloqueado. HEAD del registro difiere del checkout |
| `D:/tmp/prime-dev-wt` | Worktree | 833.31 KiB (índice Git) | `da5b5cf9118e` | KEEP | KEEP | 2 fuera de main y READY. Defer eligible drafter priming to decode `da5b5cf9118e` |
| `D:/tmp/prime-git` | Clon/raíz | 82.05 MiB | `7962082524f0` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/prime-wt` | Worktree | 93.45 MiB (índice Git) | `da5b5cf9118e` | KEEP | KEEP | 1 fuera de main y READY. Defer eligible drafter priming to decode `da5b5cf9118e` |
| `D:/tmp/promo-devclass-wt` | Worktree | 93.60 MiB (índice Git) | `859432570b96` | KEEP | KEEP | 1 fuera de main y READY. Promotion manifest: accept an engine's ARCH/NAME ladder device class `859432570b96` |
| `D:/tmp/prpub-ts-adaptive` | Worktree | 3.67 MiB (índice Git) | `bbe56514a825` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/prpub-ts-capture` | Worktree | 3.55 MiB (índice Git) | `5e2be7de84d0` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/prpub-ts-launch` | Worktree | 3.54 MiB (índice Git) | `73f8d159a8d2` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/prpub-ts-lease` | Worktree | 3.60 MiB (índice Git) | `a48b18cc435b` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/prpub-ts-pfdef` | Worktree | 3.53 MiB (índice Git) | `fa75777341c5` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/prpub-ts-placement` | Worktree | 4.83 MiB (índice Git) | `74aff4c92e17` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/prpub-ts-reprobe` | Worktree | 3.54 MiB (índice Git) | `974cea7a8846` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/q27-record-wt` | Worktree | 91.82 MiB (índice Git) | `bcf37a206362` | KEEP | KEEP | 1 fuera de main y READY. Qwen 27B HIP MTP prompt catch-up: K/V-only chunks as wide as the prompt window `bcf37a206362` |
| `D:/tmp/q27_mspf-partial` | Worktree | 9.02 MiB | `bf9d5b37fac9` | KEEP | KEEP | 2 fuera de main y READY. Run exact wide grouped Qwen HIP prefill `bf9d5b37fac9` · Registro mutuo pendiente de validar |
| `D:/tmp/q27_mspf-wt` | Worktree | 336.00 KiB | `bf9d5b37fac9` | KEEP | KEEP | 2 fuera de main y READY. Run exact wide grouped Qwen HIP prefill `bf9d5b37fac9` |
| `D:/tmp/q4d-ref` | Worktree | 170.13 MiB (índice Git) | `9d1878a4354e` | KEEP | KEEP | Commit o padre inaccesible c0fd78626405c6d9b934efef0ec7291fcc20e3d6 · Registro mutuo pendiente de validar |
| `D:/tmp/qf-beat2-hc-wt` | Worktree | 92.74 MiB (índice Git) | `ff9c191be0c1` | KEEP | KEEP | 1 fuera de main y READY. Decode hyper-mix: injection blocks dispatched first, one-pass weight tile copy, epilogue operands prefetched (same per-output FP chains) `ff9c191be0c1`. 1 por patch-id, p. ej. `4cdc2b34a4ab` → `5b620a86e8af` |
| `D:/tmp/qf-beat2-rows-wt` | Worktree | 92.74 MiB (índice Git) | `acc2f7f3617a` | KEEP | KEEP | 1 fuera de main y READY. q8_rows dense A8: batch the staged activation loads, first batch ahead of the weight prefetch (same bits, R=1 unchanged) `acc2f7f3617a`. 2 por patch-id, p. ej. `3b5b81066396` → `aa1d4f9b20ea` |
| `D:/tmp/qf-hip-wt` | Worktree | 93.62 MiB (índice Git) | `f8fd67598d51` | KEEP | KEEP | 1 fuera de main y READY. HC decode: fold the stream RMS norm into the split-K hyper projection (FusedNorm trait) `f8fd67598d51` |
| `D:/tmp/qf-hip2-wt` | Worktree | 94.47 MiB (índice Git) | `2dfc6e364f2a` | KEEP | KEEP | 2 fuera de main y READY. Qwen HIP TURBO decode_q6p: qualified cell so the model preset runs it (provisional cells are preset-excluded) `2dfc6e364f2a`. READY `3884f6b7941a53ba0fa3931bb9aa3f47d65e38eb`, `711bbeb9ba0582021d84e0dac621e2cb5062f520`, `81ad12d1ae0765791d02f7593d6ac2a1cc50863c`, `8dcfe265f4e049b458513aec1ba4ccb1288fd54a`, `acd308b565e8c1c4ddc407c4856ebb19f3fe5d65` (coord [48625](../../ds41-coord.md#L48625)) |
| `D:/tmp/qf-ple-wt` | Worktree | 92.28 MiB (índice Git) | `7a82ca39d22c` | KEEP | KEEP | 1 fuera de main y READY. Records: re-base the Qwen3.8 EXACT CLI prefill rows 2K/8K to the dense-A8 reference `951d23f32d64`. 3 por patch-id, p. ej. `7a82ca39d22c` → `74b39caddeeb` |
| `D:/tmp/qflash-cohort-wt` | Worktree | 91.31 MiB (índice Git) | `172aa4ab1e38` | KEEP | KEEP | 133 fuera de main y READY. serve cohort session: the owner may declare logprobs and logit transforms too `7edb8045030b`. 10 por patch-id, p. ej. `172aa4ab1e38` → `40a3e0228f43` |
| `D:/tmp/qgate-runner-wt` | Worktree | 91.85 MiB (índice Git) | `46a631bfbaa3` | KEEP | KEEP | 1 fuera de main y READY. Q-gate multi-prompt runner on the shared serial runner `46a631bfbaa3` |
| `D:/tmp/qn-wt` | Export | 143.39 MiB | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/qpipe2-wt` | Worktree | 93.62 MiB (índice Git) | `91110b05645f` | KEEP | KEEP | 2 fuera de main y READY. Bind ERNIE pair inspection to shared deployment budgets `91110b05645f`. 1 por patch-id, p. ej. `9fbb5f698a28` → `5ac26ceaba22` |
| `D:/tmp/qpipe3-wt` | Worktree | 93.65 MiB (índice Git) | `4a1f0330475e` | KEEP | KEEP | 3 fuera de main y READY. Bind Hy4 and Qwen 27B pair deployments to the shared planner `9200d5d089b0`. 2 por patch-id, p. ej. `4a1f0330475e` → `d773fb30bac0` |
| `D:/tmp/qr-wt` | Export | 0 B | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/qwen_lb-wsl` | Export | 100.32 MiB | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/rel-aqd` | Worktree | 3.53 MiB (índice Git) | `7f934f38baad` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-bk` | Worktree | 3.50 MiB (índice Git) | `400775f55340` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-bkm` | Worktree | 3.53 MiB (índice Git) | `79f089561357` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-held` | Worktree | 3.30 MiB (índice Git) | `41c1cc40e6fc` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-hp3` | Worktree | 3.48 MiB (índice Git) | `8264c4b1bf06` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-land` | Worktree | 3.48 MiB (índice Git) | `a47d6cab7058` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-lt727` | Worktree | 3.20 MiB (índice Git) | `77b672cfc3eb` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-pfrev` | Worktree | 3.28 MiB (índice Git) | `692f656cecb8` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-qauto` | Worktree | 3.33 MiB (índice Git) | `e006d689436a` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-sbal` | Worktree | 3.35 MiB (índice Git) | `3f014ce0ba36` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-sfo` | Worktree | 3.49 MiB (índice Git) | `3c1f7fc52d90` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-ts2` | Worktree | 3.07 MiB (índice Git) | `f6be5c93d488` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/rel-ts3` | Worktree | 3.10 MiB (índice Git) | `feb242587178` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/retire_b-wt` | Worktree | 104.49 MiB | `597af3a10694` | KEEP | KEEP | 1 fuera de main y READY. P10: Share native control state across batch and serial session owners `6de564e921cf`. 11 por patch-id, p. ej. `597af3a10694` → `dac7f8c7fabc` |
| `D:/tmp/retire_c-wt` | Clon/raíz | 91.82 MiB (índice Git) | `0b01366df817` | KEEP | KEEP | 3 fuera de main y READY. Seed declared drafter verification curves in the shared controller `0b01366df817`. 2 por patch-id, p. ej. `e8d72e1d0a34` → `587786958bae` · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/review_sana_sol` | Clon/raíz | 966.95 KiB (índice Git) | `d0c0a4685ab5` | KEEP | KEEP | Commit o padre inaccesible 7a102ab691af7a79cdb088abccd30e3ff0f70c56 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg-dflash2dev-git` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg-hipslots-meta` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg-marks` | Clon/raíz | 77.50 MiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg-marks-ready` | Clon/raíz | 1.04 MiB (índice Git) | `6f42bf48071e` | KEEP-UNTIL-MERGE | KEEP | READY `6f42bf48071ee947b604a8d398dc58cab034513b` (coord [48443](../../ds41-coord.md#L48443)) · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg-sp3-detached` | Gitdir ausente | 1020.00 KiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg-sp3-meta/worktrees/rg-sp3-detached · Sin worktree retirable y verificable |
| `D:/tmp/rg-sp3-wt` | Gitdir ausente | 107.27 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg-sp3-meta/worktrees/rg-sp3-wt · Sin worktree retirable y verificable |
| `D:/tmp/rg-w4a4-moe-wt` | Worktree | 93.98 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_arena-wt` | Worktree | 63.48 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_cohortbind-ready-wt` | Worktree | 200.68 KiB (índice Git) | `c8ad4da913f6` | KEEP | KEEP | 1 fuera de main y READY. gemma4: bind CUDA projection to shared cohort serving `506414321225`. READY `c8ad4da913f63196d48f115d7b121bc3df5f0f81`, `1a3c504ecd8e6dc2490d7ad4d4137e5d476deb1e` (coord [48422](../../ds41-coord.md#L48422), [48605](../../ds41-coord.md#L48605)) |
| `D:/tmp/rg_cohortbind-wt` | Worktree | 75.23 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_conformance-wt` | Worktree | 82.27 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_cudasp4` | Worktree | 50.18 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_cudasp4-wt` | Worktree | 1.15 MiB (índice Git) | `b3ca306b5e8f` | KEEP | KEEP | 4 fuera de main y READY. cuda: compile SP4 MMA1 rows with standard constexpr rules `ec2e9a6dbe50`. READY `b3ca306b5e8f64d4d78f7983debb1225fc922722`, `6aa5ee4779b5e3fcfb4b50819e239cd52b07839a`, `a14f320c2758cab2bc0184a4172f1f30499e914a` (coord [48550](../../ds41-coord.md#L48550), [48622](../../ds41-coord.md#L48622)) |
| `D:/tmp/rg_dflash2dev-git` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg_dflash2dev-wt` | Worktree | 94.33 MiB (índice Git) | `c3fc48d8270d` | KEEP | KEEP | 1 fuera de main y READY. spec: align resident DFlash row operations with the host oracle `f601179f0c39`. READY `c3fc48d8270dad5ab5b4e4c2a6d69794a578794a` (coord [48394](../../ds41-coord.md#L48394)) |
| `D:/tmp/rg_draftgraph-wt` | Worktree | 95.60 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_flashmtp-impl` | Gitdir ausente | 2.01 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_flashmtp-git/worktrees/rg_flashmtp-impl · Sin worktree retirable y verificable |
| `D:/tmp/rg_flashmtp-worktree` | Gitdir ausente | 25.02 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_flashmtp-git/worktrees/rg_flashmtp-worktree · Sin worktree retirable y verificable |
| `D:/tmp/rg_flashmtp-wt` | Gitdir ausente | 42.60 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_flashmtp-git/worktrees/rg_flashmtp-wt · Sin worktree retirable y verificable |
| `D:/tmp/rg_flashtiles-worktree` | Worktree | 9.88 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_gdnreplay-wt` | Worktree | 67.07 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_hy4panel-worktree` | Worktree | 89.33 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_inkconv-final-wt` | Gitdir ausente | 612.00 KiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_inkconv-final-git/worktrees/rg_inkconv-final-wt · Sin worktree retirable y verificable |
| `D:/tmp/rg_inkconv-patch-wt` | Worktree | 271.92 KiB (índice Git) | `208b79a7da24` | KEEP | KEEP | 1 fuera de main y READY. Add shared resident conversation checkpoints for cohorts `208b79a7da24` |
| `D:/tmp/rg_inkconv-wt` | Worktree | 66.73 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_lanekv` | Worktree | 15.69 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_lanekv-wt` | Worktree | 920.71 KiB (índice Git) | `4cd0eb45468e` | KEEP | KEEP | 1 fuera de main y READY. Share prepared BF16 key tiles across decode rows `781cbbfbe876`. READY `4cd0eb45468e23cd7bee262c001c1233cdc7e3f8` (coord [48462](../../ds41-coord.md#L48462)) |
| `D:/tmp/rg_lanespec-delivery-wt` | Gitdir ausente | 768.00 KiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_lanespec-git/worktrees/rg_lanespec-delivery-wt · Sin worktree retirable y verificable |
| `D:/tmp/rg_lanespec-wt` | Gitdir ausente | 107.27 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_lanespec-git/worktrees/rg_lanespec-wt · Sin worktree retirable y verificable |
| `D:/tmp/rg_liveness27-source` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg_liveness27-sparse-wt` | Gitdir ausente | 1.07 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_liveness27.git/worktrees/rg_liveness27-sparse-wt · Sin worktree retirable y verificable |
| `D:/tmp/rg_liveness27-wt` | Gitdir ausente | 4.88 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_liveness27.git/worktrees/rg_liveness27-wt · Sin worktree retirable y verificable |
| `D:/tmp/rg_longkv-git` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg_longkv-wt` | Worktree | 6.14 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_mxfp8-final` | Worktree | 771.63 KiB (índice Git) | `ad20e4b9dbbd` | KEEP | KEEP | 1 fuera de main y READY. moe: fuse grouped MXFP8 activation quantization in prompt prefill `113131dfe065`. READY `ad20e4b9dbbdfcf50aa3495719cb8f1beb4cbdd2` (coord [48479](../../ds41-coord.md#L48479)) |
| `D:/tmp/rg_pdl-impl` | Gitdir ausente | 107.27 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_pdl-git · Sin worktree retirable y verificable |
| `D:/tmp/rg_pdl-worktree` | Gitdir ausente | 764.00 KiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_pdl-git/worktrees/rg_pdl-worktree · Sin worktree retirable y verificable |
| `D:/tmp/rg_pdl-wt` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg_routeprune-wt` | Worktree | 14.99 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_rowsplan-final-wt` | Worktree | 500.00 KiB | `13a758b47aa7` | KEEP | KEEP | 1 fuera de main y READY. Plan fixed-tree dense rows and bind wide verify and A8 decode `a0968e2439b8`. READY `13a758b47aa74ae5bf5a6134236da6f6f0d0431f` (coord [48453](../../ds41-coord.md#L48453)) |
| `D:/tmp/rg_rowsplan-sparse-wt` | Worktree | 1.10 MiB (índice Git) | `ef1763deaf80` | KEEP | KEEP | 1 fuera de main y READY. Plan fixed-tree dense rows and bind wide verify and A8 decode `ef1763deaf80` |
| `D:/tmp/rg_rowsplan-wt` | Worktree | 89.36 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_runahead` | Worktree | 9.98 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_runahead-wt` | Clon/raíz | 44.00 KiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/rg_verifycost-wt` | Worktree | 3.03 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_w4a4moe-delivery-wt` | Worktree | 820.00 KiB | `5ecb961029ea` | KEEP | KEEP | 1 fuera de main y READY. Gate grouped MoE prefill operand selection by sealed bands `d2a73d972e54`. READY `5ecb961029eaf142cde947db0abf775fd9289c32` (coord [48458](../../ds41-coord.md#L48458)) |
| `D:/tmp/rg_w4a4moe-stage-wt` | Worktree | 784.75 KiB (índice Git) | `65f8b16e95bb` | KEEP | KEEP | 1 fuera de main y READY. Gate grouped MoE prefill operand selection by sealed bands `65f8b16e95bb` |
| `D:/tmp/rg_w4a4moe-wt` | Worktree | 64.00 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_w6draft-wt` | Worktree | 94.36 MiB (índice Git) | `bb5a3009046a` | KEEP | KEEP | 1 fuera de main y READY. core: add Q6P32 WMMA projections for speculative drafters `ae973a06e1fc`. READY `bb5a3009046aa294fe543865a46e41044730a429`, `64eac6943bf55f119bdad02d82bc0b3e2fd7ba33` (coord [48394](../../ds41-coord.md#L48394), [48605](../../ds41-coord.md#L48605)) |
| `D:/tmp/rg_weightdata` | Gitdir ausente | 62.82 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_weightdata-meta/worktrees/rg_weightdata · Sin worktree retirable y verificable |
| `D:/tmp/rg_weightdata-wt` | Gitdir ausente | 1012.00 KiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg_weightdata-meta/worktrees/rg_weightdata-wt · Sin worktree retirable y verificable |
| `D:/tmp/rg_widecopy-wt` | Worktree | 14.42 MiB | `1fce665d70b5` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Worktree bloqueado |
| `D:/tmp/rg_widthgraph-wt` | Gitdir ausente | 15.35 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rg-widthgraph.git/worktrees/rg_widthgraph-wt · Sin worktree retirable y verificable |
| `D:/tmp/rmtri6-wt` | Gitdir ausente | 105.11 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rmtri6-git/worktrees/rmtri6-wt · Sin worktree retirable y verificable |
| `D:/tmp/rmtri7-wt` | Gitdir ausente | 105.46 MiB | — | KEEP | KEEP | Gitdir inaccesible: /tmp/rmtri7-git/worktrees/rmtri7-wt · Sin worktree retirable y verificable |
| `D:/tmp/Saganaki22-ComfyUI-sol-attn-audit` | Clon/raíz | 384.00 KiB | `930a4d6e432f` | KEEP | KEEP | Historia independiente de Strix. v0.1.0 1360cd1fa32a · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/samp_t-repo` | Clon/raíz | 83.69 MiB | `000000000000` | KEEP | KEEP | Commit o padre inaccesible 0000000000000000000000000000000000000000 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/samp_t-wt` | Worktree | 94.46 MiB (índice Git) | `a5f4cba5ce2f` | KEEP | KEEP | 3 fuera de main y READY. Keep ERNIE and scored cohort drafts active under sampling `a5f4cba5ce2f` · CLAIM de samp_t para muestreo compartido. HEAD del registro difiere del checkout |
| `D:/tmp/sc-replyend2` | Worktree | 93.31 MiB (índice Git) | `8ae167180cb0` | KEEP | KEEP | 1 fuera de main y READY. Qwen RTX serve: keep the reply end for follow-up turns (--reply-cache) `8ae167180cb0` |
| `D:/tmp/selexit-wt` | Worktree | 92.01 MiB (índice Git) | `20902cf8e268` | KEEP | KEEP | 2 fuera de main y READY. qwen35 hip: execute the looped depth with the loop adapter (--loop N, quality option) `f454bdd32ff9`. 6 por patch-id, p. ej. `20902cf8e268` → `ba4addb46ec4` |
| `D:/tmp/sg-wt` | Export | 0 B | — | KEEP | KEEP | Checkout o export sin metadatos Git recuperables · Sin worktree retirable y verificable |
| `D:/tmp/shortpf-git` | Clon/raíz | 83.20 MiB | `7962082524f0` | KEEP | KEEP | Historia independiente de Strix. docs: product spec, portal design and mockups ddbbbb231b8f · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/shortpf-shared-wt` | Worktree | 635.73 KiB (índice Git) | `c7360bb5b8f0` | KEEP | KEEP | 1 fuera de main y READY. Skip unread MTP outputs during prefill catch-up `34f7c142e5b1`. 2 por patch-id, p. ej. `c7360bb5b8f0` → `99b574ed6c01` |
| `D:/tmp/shortpf-wt` | Worktree | 93.30 MiB (índice Git) | `1e43951aa4cd` | DELETE-OK | KEEP | 1 por patch-id, p. ej. `1e43951aa4cd` → `86e95f508cfd` · Registro mutuo pendiente de validar |
| `D:/tmp/sp4hip-wt` | Worktree | 94.46 MiB (índice Git) | `b63db4abc470` | KEEP-UNTIL-MERGE | KEEP | READY `b63db4abc470e1d37ddc9b715c4c2a045408dfb9` (coord [48716](../../ds41-coord.md#L48716)) · CLAIM de sp4_hip para SP4 compartido. HEAD del registro difiere del checkout |
| `D:/tmp/sp4rev-wt` | Worktree | 94.36 MiB (índice Git) | `13b160d5b0c0` | KEEP-UNTIL-MERGE | KEEP | READY `13b160d5b0c0a4ef1b65e356489c15ab548ffa5f`, `6aa5ee4779b5e3fcfb4b50819e239cd52b07839a`, `7ae3e7191220c9475f9840a586c6a47cdbf0e637`, `92ecf514af6c1990be382c62d6c9c05bb51261b6`, `a14f320c2758cab2bc0184a4172f1f30499e914a`, `b3ca306b5e8f64d4d78f7983debb1225fc922722` (coord [48550](../../ds41-coord.md#L48550), [48622](../../ds41-coord.md#L48622), [48638](../../ds41-coord.md#L48638)) · CLAIM reciente de sp4_review2 |
| `D:/tmp/spec_layout-wt` | Worktree | 91.84 MiB (índice Git) | `e99f967da745` | KEEP | KEEP | 8 fuera de main y READY. test(spec): follow canonical drafter sources in host audits `ee3531f9ec0b`. 6 por patch-id, p. ej. `e99f967da745` → `d8135569b065` |
| `D:/tmp/srvcli-wt` | Worktree | 93.45 MiB (índice Git) | `486d7c4d9aa2` | KEEP | KEEP | 1 fuera de main y READY. serve: consume the CLI resolvers for Qwen 27B MTP, Qwen route admission, ERNIE, Hy4, Gemma streams, Inkling lanes/sampler `486d7c4d9aa2` · HEAD del registro difiere del checkout |
| `D:/tmp/ss-3tier-io` | Worktree | 2.28 MiB (índice Git) | `2b27893b8bb8` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-aqd` | Worktree | 3.53 MiB (índice Git) | `5234b30db405` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-bisect-f6e` | Worktree | 3.07 MiB (índice Git) | `f6e4167044e4` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-bk` | Worktree | 3.50 MiB (índice Git) | `5fb4e5eb79bf` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-bkm` | Worktree | 3.53 MiB (índice Git) | `6498d7f40ee5` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-bkmine` | Worktree | 3.53 MiB (índice Git) | `f8a7d1221723` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-glmstack` | Worktree | 3.14 MiB (índice Git) | `46938d07a3d7` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-gt` | Worktree | 3.49 MiB (índice Git) | `aa4003fab3b6` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-h2d` | Worktree | 3.33 MiB (índice Git) | `5ae0fd41f4a4` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-held` | Worktree | 3.30 MiB (índice Git) | `27c42e057dbc` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-hp3` | Worktree | 3.48 MiB (índice Git) | `8264c4b1bf06` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-landing` | Worktree | 3.38 MiB (índice Git) | `9393ae7633b7` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-landpr` | Worktree | 3.48 MiB (índice Git) | `5b0831c4e7bd` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-lease` | Worktree | 2.69 MiB (índice Git) | `2d5ee5cfea6f` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-lh` | Worktree | 3.42 MiB (índice Git) | `21e72d389bc0` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-lt602` | Worktree | 3.15 MiB (índice Git) | `f0573bb51323` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-lt602-rev` | Worktree | 3.15 MiB (índice Git) | `f0573bb51323` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-lt727` | Worktree | 3.19 MiB (índice Git) | `a00e74b52c70` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-lt727-rev` | Worktree | 3.19 MiB (índice Git) | `a00e74b52c70` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-lyield` | Worktree | 3.43 MiB (índice Git) | `4032af33c273` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-md-ser` | Worktree | 3.10 MiB (índice Git) | `98c3719b19f3` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 |
| `D:/tmp/ss-mdec-d2569df` | Worktree | 3.49 MiB (índice Git) | `d2569df3663b` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-mmrtxpf` | Clon/raíz | 1.27 MiB (índice Git) | `a11e19521ee9` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/ss-next` | Worktree | 3.00 MiB (índice Git) | `ea1158c5c5d2` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-pack-fix` | Worktree | 3.00 MiB (índice Git) | `b1c5f76d4476` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-pack-rev` | Worktree | 2.99 MiB (índice Git) | `d4254da5df4b` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-persist` | Worktree | 1.77 MiB (índice Git) | `c0dfc493aa6a` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-pflip` | Worktree | 3.48 MiB (índice Git) | `d2a0b2ad5823` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-pfrev` | Worktree | 3.28 MiB (índice Git) | `cce7771684c2` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-pub` | Worktree | 1.81 MiB (índice Git) | `832efd412c8a` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-pubmain` | Worktree | 3.49 MiB (índice Git) | `d2569df3663b` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-qauto` | Worktree | 3.33 MiB (índice Git) | `acbe17262d1d` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-relmerge` | Worktree | 3.01 MiB (índice Git) | `b5b0a77cd523` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-rp` | Worktree | 3.49 MiB (índice Git) | `61c27c368435` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-rpmine` | Worktree | 3.54 MiB (índice Git) | `94ac1ac897c6` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-sbal` | Worktree | 3.32 MiB (índice Git) | `88a8f09b4da6` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-sfo` | Worktree | 3.49 MiB (índice Git) | `bbda5b4219d7` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/ss-vram` | Worktree | 2.20 MiB (índice Git) | `053c4abe496c` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/stack2-cand` | Worktree | 90.59 MiB (índice Git) | `aebbcd10716e` | KEEP | KEEP | 293 fuera de main y READY. Layering ratchet: the shared pair control leaves one spin-wait in the xport channel (3 -> 1) `aebbcd10716e`. 1 por árbol Git idéntico |
| `D:/tmp/stackA-wt` | Worktree | 92.89 MiB (índice Git) | `779868397e16` | KEEP | KEEP | 7 fuera de main y READY. Add opt-in E4M3 RNE KV shadows for dense decode `ea859d93675a`. 7 por patch-id, p. ej. `8b0913209452` → `3e5188c3a733` |
| `D:/tmp/stackB-wt` | Worktree | 92.74 MiB (índice Git) | `751bd23d974a` | KEEP | KEEP | 6 fuera de main y READY. Keep moved drafter fixtures and source audits bound to canonical paths `64af195a1fa0`. 12 por patch-id, p. ej. `751bd23d974a` → `9e0b4bfce81e` |
| `D:/tmp/strix-halo-engine-lab` | Checkout | — | — | KEEP | KEEP | Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional-locks', '--git-dir=/mnt/d/tmp/strix-halo-engine-lab/.git', 'for-each- · Checkout principal. Sin worktree retirable y verificable |
| `D:/tmp/strix-stream` | Clon/raíz | 1.48 MiB (índice Git) | `442aef057207` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/strix-stream-adaptive` | Worktree | 1.75 MiB (índice Git) | `e24b88682f52` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/strix-stream-coldload` | Worktree | 1.51 MiB (índice Git) | `536312060a4f` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Registro mutuo pendiente de validar |
| `D:/tmp/tests_cov-wt` | Worktree | 90.05 MiB (índice Git) | `0b020b4ae502` | KEEP | KEEP | 1 fuera de main y READY. Test pair record defaults and unify MiniMax decode exchange selection `8849b7221012`. 2 por patch-id, p. ej. `0b020b4ae502` → `30df5ccc26ef` |
| `D:/tmp/tf1667-src` | Clon/raíz | 130.86 MiB (índice Git) | `a39a232f777a` | KEEP | KEEP | Historia independiente de Strix. TensorFold: a CLI engine with an OpenAI-compatible endpoint 094f5e4d74b5 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/tm-glm_rtx2-route` | Worktree | 90.46 MiB (índice Git) | `0f41fa0f2888` | KEEP | KEEP | 175 fuera de main y READY. GLM RTX producer: hc_projection packed by default (full-card decode == fresh prefill at 1K/8K, tokens equal, warm decode +10 % at 1K / +8 % at 8K in one-load ABABs) `0f41fa0f2888` |
| `D:/tmp/tm-lpimpl` | Worktree | 94.61 MiB (índice Git) | `a57ca7cc666f` | KEEP | KEEP | 4 fuera de main y READY. inkling2: one-line receipt strings for the dense A4W4 prompt-only rows `a57ca7cc666f`. READY `20b6202613b54a18d7e7996a9ae4ffc639294d49`, `2533ab2fce734896c43af0360447e00461a2c432`, `388abea4df013ae56af25291d1f09cc6aced6dd6`, `5c3c7c2f705978340e33cda9701c22456cef4353`, `64c30071f1fce32c1b08ea19950a2235cede0e27`, `67ec657af56c5fe6289474eecc3f2fdd7830fa50`, `6901600b8156afa04b589e0eaaf400509355d321`, `7dba967f30b3db2473123326a6cd2f3f15db8eb2` y 13 más en el índice (coord [48574](../../ds41-coord.md#L48574)) · CLAIM de lp_impl para prefill low-bit |
| `D:/tmp/train-a` | Clon/raíz | 82.20 MiB (índice Git) | `06f0492791d1` | KEEP | KEEP | Historia independiente de Strix. bootstrap offline Strix Halo engine lab c83e10b3dd66 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/train-b` | Clon/raíz | 82.67 MiB (índice Git) | `501184ba7b5d` | KEEP | KEEP | Historia independiente de Strix. bootstrap offline Strix Halo engine lab c83e10b3dd66 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/train-c` | Clon/raíz | 83.04 MiB (índice Git) | `b6c837735e5b` | KEEP | KEEP | Historia independiente de Strix. bootstrap offline Strix Halo engine lab c83e10b3dd66 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/trellis-amd/wt-tp-real-fixtures` | Worktree | 131.77 MiB (índice Git) | `546d697d4ef6` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-tp-splitk-dense` | Worktree | 175.01 MiB (índice Git) | `7b5b9b39044b` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-tp-upstream-ab` | Worktree | 132.81 MiB (índice Git) | `2c210ef1b7d1` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-trpf` | Worktree | 3.17 MiB (índice Git) | `45d7ff812ed3` | KEEP | KEEP | Historia independiente de Strix. strix-trellis: independent EXL3/QTIP trellis inference library for AMD Strix Halo (gfx1151) 5acf0905a358 · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-trpf3` | Worktree | 3.18 MiB (índice Git) | `1022c257b748` | KEEP | KEEP | Historia independiente de Strix. strix-trellis: independent EXL3/QTIP trellis inference library for AMD Strix Halo (gfx1151) 5acf0905a358 · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-v12-runtime-qa` | Worktree | 46.48 MiB (índice Git) | `3847cf321f2a` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-v13-groups-review` | Worktree | 57.28 MiB (índice Git) | `cefaca4bcbf0` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-wmma` | Worktree | 384.95 KiB (índice Git) | `795cd324b516` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-wmma-blocked` | Worktree | 10.88 MiB (índice Git) | `64e17c4e4914` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-wmma-blocked-submit` | Worktree | 14.16 MiB (índice Git) | `59b8edd8c51e` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-wmma-decoder-core` | Worktree | 40.25 MiB (índice Git) | `c05931f60939` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-wmma-decoder-review` | Worktree | 37.21 MiB (índice Git) | `d2dc6374b00e` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-wmma-packed-probe` | Worktree | 43.37 MiB (índice Git) | `101786c831f8` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-amd/wt-wmma-register` | Worktree | 21.95 MiB (índice Git) | `1cc72a32568c` | KEEP | KEEP | Historia independiente de Strix. Initialize independent AMD trellis project 541bb5a5c9fa · Registro mutuo pendiente de validar |
| `D:/tmp/trellis-lib-audit` | Worktree | 3.32 MiB (índice Git) | `cca10df4c591` | KEEP | KEEP | Historia independiente de Strix. strix-trellis: independent EXL3/QTIP trellis inference library for AMD Strix Halo (gfx1151) 5acf0905a358 · Registro mutuo pendiente de validar |
| `D:/tmp/trunk-mig-wt` | Worktree | 88.76 MiB (índice Git) | `d3cebf44db43` | KEEP | KEEP | 172 fuera de main y READY. Inkling gate CLI test: served drafts by live lanes follow the model data (7, 2) `d3cebf44db43` |
| `D:/tmp/ts-dsrtx` | Clon/raíz | 1.60 MiB (índice Git) | `58fed0514664` | KEEP | KEEP | Historia independiente de Strix. strix-stream v1: descriptor, planner, resident set, prefetch, sources, C ABI, CUDA backend, HIP stub cf8705ac73c6 · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/turbo_bar-checkout` | Clon/raíz | 94.46 MiB (índice Git) | `9da00b839eeb` | KEEP | KEEP | 1 fuera de main y READY. Relax TURBO gate v2 acceptance limits `405bd5ae731a`. READY `9da00b839eebe6315881becb47e1846ce2420a31` (coord [48631](../../ds41-coord.md#L48631)) · Raíz de un repositorio, con posibles refs y dependencias |
| `D:/tmp/wslfails-wt` | Worktree | 92.27 MiB (índice Git) | `b22d8a6ddc5b` | KEEP | KEEP | 3 fuera de main y READY. Drive the cohort draft premium fixture with its fake clock `95fb2ff492ea`. 6 por patch-id, p. ej. `b22d8a6ddc5b` → `e7282c9e3b8c` |
| `D:/tmp/wt-coh5c` | Worktree | 87.91 MiB (índice Git) | `7a5b418155c1` | KEEP | KEEP | 1 fuera de main y READY. moe_core: HIP microscaled R1 plan runs 8+ routed rows as an expert union `7a5b418155c1` |
| `D:/tmp/wt-inventory-wt` | Worktree | 94.45 MiB (índice Git) | `bf1224d3284f` | DELETE-OK | KEEP | Todas las puntas alcanzables en la base · Entrega privada del inventario. Registro mutuo pendiente de validar |
| `D:/tmp/ernie-tp3-wt` | Worktree | 107.46 MiB | `2be7297c3a19` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `2be7297c3a190e928bbbfb12f17d1ba764d7dd25`, `b584d8181c7ed9851b729aa7a90ba33ff786444a`, `c8a7934f116fbe9a1982e621d668ba22ac93ca32`, `dfdbc0c575698542c87daa203ec7676f0b09dd49` (coord [48631](../../ds41-coord.md#L48631)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/fx_cuda-fix-wt` | Worktree | 4.00 KiB | `f7036890e781` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `f7036890e781a5c5b491d3b578a6ed536ceb8b16` (coord [48567](../../ds41-coord.md#L48567)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/fx_pfint-wt` | Worktree | 107.55 MiB | `ad538b894c64` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `ad538b894c6414ef13778989cfb503045c62bc08`, `20b6202613b54a18d7e7996a9ae4ffc639294d49`, `2533ab2fce734896c43af0360447e00461a2c432`, `388abea4df013ae56af25291d1f09cc6aced6dd6`, `5c3c7c2f705978340e33cda9701c22456cef4353`, `64c30071f1fce32c1b08ea19950a2235cede0e27`, `67ec657af56c5fe6289474eecc3f2fdd7830fa50`, `6901600b8156afa04b589e0eaaf400509355d321` y 13 más en el índice (coord [48574](../../ds41-coord.md#L48574)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/mr_glm-worktree` | Worktree | 94.33 MiB (índice Git) | `19c0ad287806` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `19c0ad287806e517bb6df6256c4fd7015d6bdbbb`, `40e453169924264f91ce9feed2e369f6fc5b48c4` (coord [48388](../../ds41-coord.md#L48388), [48409](../../ds41-coord.md#L48409), [48460](../../ds41-coord.md#L48460)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/mr_ink-wt` | Worktree | 94.32 MiB (índice Git) | `9c4bd52c7982` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `9c4bd52c79826ceebea9954505f4b58b8569885a`, `654e6f22db0b6924afbb1b570d5090825233d60d` (coord [48460](../../ds41-coord.md#L48460)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/mr_qflash-direct-wt` | Worktree | 94.33 MiB (índice Git) | `0e55ce89fbf9` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `0e55ce89fbf9ef4e58b20d66129aa58ae613c2cb`, `37c836fbd8206dd9904306771694632181d0183a` (coord [48460](../../ds41-coord.md#L48460)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/readme_cur-docs` | Worktree | 613.96 KiB (índice Git) | `4311580fac72` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `4311580fac7278717599f7d583c102eb27efa509` (coord [48445](../../ds41-coord.md#L48445)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg-conformance-wt` | Worktree | 916.00 KiB | `8aa1470dd13b` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `8aa1470dd13b7dde54d2f70c188c6a71fd639dc1` (coord [48410](../../ds41-coord.md#L48410)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg-hipslots-delivery` | Worktree | 525.36 KiB (índice Git) | `d70616a8cc7e` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `d70616a8cc7e19728950f8455d7f2a60c0c498a4`, `cd4331bf1267c43e02d85f299ace16639ce586c2` (coord [48435](../../ds41-coord.md#L48435)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg-widthgraph` | Worktree | 29.12 KiB (índice Git) | `b4457f45ae14` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `b4457f45ae14886384472e0316e24e00ba985089`, `f5ed56b35b74311c094f8a371f993fc8e54f9e34` (coord [48418](../../ds41-coord.md#L48418), [48605](../../ds41-coord.md#L48605)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_arena-host-wt` | Worktree | 257.66 KiB (índice Git) | `5e8ede2bb1e0` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `5e8ede2bb1e0fca3ad26ba1799601e340627f5fa`, `324688ceb7108eefc34ef4830ee578ec544bb30a` (coord [48402](../../ds41-coord.md#L48402), [48409](../../ds41-coord.md#L48409), [48605](../../ds41-coord.md#L48605)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_draftgraph-ready` | Worktree | 336.72 KiB (índice Git) | `fda31840f3f1` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `fda31840f3f13b15a04c8149bba4ab9e0440ec4d` (coord [48454](../../ds41-coord.md#L48454), [48638](../../ds41-coord.md#L48638)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_draftrunner-delivery` | Worktree | 979.10 KiB (índice Git) | `16e5764b05d1` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `16e5764b05d1320ff017d5e5c095b8f385433a03`, `b1e9d5fa2d0ff71d6a5f635cce0272c737f93556` (coord [48464](../../ds41-coord.md#L48464), [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_flashtiles-wt` | Worktree | 75.84 KiB (índice Git) | `0388813db05e` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `0388813db05ecc2dc7ae2cbfbcbc0d22105e945b` (coord [48447](../../ds41-coord.md#L48447)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_gdnreplay-host-wt` | Worktree | 824.00 KiB | `9b18967e02e7` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `9b18967e02e7227acec7b05231b74dc801126e2e` (coord [48429](../../ds41-coord.md#L48429)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_hy4panel-wt` | Worktree | 28.85 KiB (índice Git) | `75ba6f6aea3c` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `d803fcf6404c723dfda8cd4f8e07fc361f3403c9`, `d2cf41aac8f5051a31af0ac5cb339cecabaffbc1` (coord [48436](../../ds41-coord.md#L48436), [48605](../../ds41-coord.md#L48605)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_inkkv-commit-wt` | Worktree | 1.17 MiB (índice Git) | `428ea8cc44ab` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `428ea8cc44abf74aae9977ac86fcf70d57ba517a`, `8c4285a4cc2aebf5130a23f239422d12cc5cc939` (coord [48468](../../ds41-coord.md#L48468)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_inkkv-final-wt` | Worktree | 1.25 MiB | `47f4638488f1` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `428ea8cc44abf74aae9977ac86fcf70d57ba517a`, `8c4285a4cc2aebf5130a23f239422d12cc5cc939` (coord [48468](../../ds41-coord.md#L48468)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_inkkv-ready-wt` | Worktree | 1.17 MiB (índice Git) | `59c867500d6c` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `8c4285a4cc2aebf5130a23f239422d12cc5cc939` (coord [48468](../../ds41-coord.md#L48468)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_keyedsample-wt` | Worktree | 94.34 MiB (índice Git) | `83ef446dc548` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `83ef446dc54869aac5109484a8c65b53053d9685` (coord [48421](../../ds41-coord.md#L48421)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_longkv` | Worktree | 29.90 KiB (índice Git) | `c53a627c10a2` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `c53a627c10a2395f18ea33858fa87d60f2d5c45e` (coord [48400](../../ds41-coord.md#L48400), [48409](../../ds41-coord.md#L48409)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_mxfp8-wt` | Worktree | 94.36 MiB (índice Git) | `ad20e4b9dbbd` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `ad20e4b9dbbdfcf50aa3495719cb8f1beb4cbdd2` (coord [48479](../../ds41-coord.md#L48479)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_r1union-fix` | Worktree | 731.94 KiB (índice Git) | `aec09b81e390` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `aec09b81e390a42c6a3a275a4fcd93ea8ac8e537`, `1a8ed7958b0cf48b950b2a2ac107eaeab7992bed`, `21685dbebea845ee507e75829f7e07e537a3f243` (coord [48461](../../ds41-coord.md#L48461), [48490](../../ds41-coord.md#L48490), [48500](../../ds41-coord.md#L48500)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_r1union-ready` | Worktree | 979.28 KiB (índice Git) | `21685dbebea8` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `21685dbebea845ee507e75829f7e07e537a3f243`, `1a8ed7958b0cf48b950b2a2ac107eaeab7992bed` (coord [48461](../../ds41-coord.md#L48461), [48500](../../ds41-coord.md#L48500)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_r1union-verify` | Worktree | 978.80 KiB (índice Git) | `3678ccb92e07` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `1a8ed7958b0cf48b950b2a2ac107eaeab7992bed` (coord [48461](../../ds41-coord.md#L48461), [48500](../../ds41-coord.md#L48500)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_residency-wt` | Worktree | 29.12 KiB (índice Git) | `941c4fe06d73` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `941c4fe06d73acdada0653b6b8dad066f4332954` (coord [48432](../../ds41-coord.md#L48432)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_routeprune-worktree` | Worktree | 675.97 KiB (índice Git) | `b8a5151a5832` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `b8a5151a583271f402682660f57fe96ae6a9c7e3`, `f86491ff0de11bad880742800684b0084e6d8868` (coord [48408](../../ds41-coord.md#L48408), [48409](../../ds41-coord.md#L48409)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_rowmask` | Worktree | 94.32 MiB (índice Git) | `34714050b2ae` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `34714050b2aea794fcb492f3e0a95b1f2e27a26e`, `f1cf33483aee439399cea1ccd85055d52cdc236a` (coord [48394](../../ds41-coord.md#L48394), [48605](../../ds41-coord.md#L48605)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_runahead_sparse` | Worktree | 147.88 KiB (índice Git) | `32cc208556f3` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `32cc208556f3be917a8f6ef041afc4d1ab984101` (coord [48441](../../ds41-coord.md#L48441)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_tileplan-wt` | Worktree | 796.71 KiB (índice Git) | `c08473e009bd` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `c08473e009bd596f1c5867b142d2fd4a4bb5860f` (coord [48407](../../ds41-coord.md#L48407), [48409](../../ds41-coord.md#L48409)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_verifycost-detached` | Worktree | 840.00 KiB | `df2d7eb39948` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `df2d7eb39948a766e45c148b4cb90278fdeb2dc7`, `1247e480cc4b56e82d7aa707c6ed36aebfaa0c72` (coord [48442](../../ds41-coord.md#L48442)) · Estado local pendiente de la vista previa posmerge |
| `D:/tmp/rg_widecopy-code-wt` | Worktree | 1.74 MiB (índice Git) | `daf0050d5952` | KEEP-UNTIL-MERGE | KEEP-UNTIL-MERGE | READY `c6efeb6a8f2a01d751ff0681aad335bb1b305410` (coord [48605](../../ds41-coord.md#L48605)) · Estado local pendiente de la vista previa posmerge |

## Bundles Git

| Bundle | Tamaño | Puntas | Clase por contenido | Evidencia | Referencias |
| --- | ---: | --- | --- | --- | --- |
| `D:/tmp/brfold3.bundle` | 7.70 KiB | `37d5cdcf928c` | DELETE-OK | 4 por patch-id, p. ej. `7fbd57134867` → `9328dbc78394` | `wave4/merge/brfold3-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/eng-pf-sumexp-receipt.bundle` | 1.62 KiB | `66052b8149e1` | DELETE-OK | 1 por árbol Git idéntico | `wave4/glmpair/STATE.md`, `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-metimer.bundle` | 2.09 KiB | `d08ca0dd5fc5` | DELETE-OK | 1 por patch-id, p. ej. `d08ca0dd5fc5` → `c84473641b6b` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-rb2-f0b906010.bundle` | 17.84 KiB | `f0b90601069e` | DELETE-OK | Todas las puntas alcanzables en la base | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-tokcli.bundle` | 1.93 KiB | `5e88289461f9` | DELETE-OK | Todas las puntas alcanzables en la base | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/agyE-wsl.bundle` | 7.71 KiB | `13784c3ae104` | DELETE-OK | 2 por patch-id, p. ej. `13784c3ae104` → `6588a1c57936` | `wave4/mergeagyE-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/auditopen-wsl.bundle` | 22.08 KiB | `a6b59299afc4` | DELETE-OK | 4 por patch-id, p. ej. `a6b59299afc4` → `6ba2ead8f8fe` | `wave4/mergeauditopen-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dcx_spec-wsl.bundle` | 15.17 KiB | `19155a603747` | DELETE-OK | 3 por patch-id, p. ej. `19155a603747` → `7162180b88b7` | `wave4/merge/dcx_spec-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dx_kvread-wsl.bundle` | 17.98 KiB | `bb3b38a346bf` | DELETE-OK | 1 por patch-id, p. ej. `bb3b38a346bf` → `8794233ff6f6` | `wave4/merge/dx_kvread-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_i-main.bundle` | 122.85 KiB | `ee86b5d68dd4` | DELETE-OK | Todas las puntas alcanzables en la base | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/merge/g_o070/g_o070.bundle` | 10.85 KiB | `41b6c6bb141d` | DELETE-OK | 1 por patch-id, p. ej. `41b6c6bb141d` → `eedcafbbd917` | `wave4/merge/g_o070-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/g_o143.bundle` | 7.31 KiB | `307de1dce852` | DELETE-OK | 1 por patch-id, p. ej. `307de1dce852` → `fbea84ccc87a` | `wave4/mergeg_o143-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/g_o320.bundle` | 9.31 KiB | `b353be21e6d6` | DELETE-OK | 1 por patch-id, p. ej. `b353be21e6d6` → `da4c0ed2812d` | `wave4/merge/g_o320-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ink_dec.bundle` | 6.13 KiB | `e8ff5df00146` | DELETE-OK | 2 por patch-id, p. ej. `e8ff5df00146` → `447114dd0940` | `wave4/merge/ink_dec-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/lv_ink.bundle` | 3.71 KiB | `357e816d569c` | DELETE-OK | 1 por patch-id, p. ej. `357e816d569c` → `68abfd120f4b` | `wave4/merge/lv_ink-REPORT.md`, `wave4/next1112/integ16b-STATE.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/mia_sw-host.bundle` | 3.95 KiB | `b2a5705214bd` | DELETE-OK | 2 por patch-id, p. ej. `b2a5705214bd` → `53bbf5199375` | `wave4/merge/mia_sw-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/moe_group.bundle` | 3.73 KiB | `b703e3081586` | DELETE-OK | 1 por patch-id, p. ej. `b703e3081586` → `2e591e130d4a` | `wave4/merge/moe_group-REPORT.md`, `wave4/merge/stackA-task.md`, `wave4/next1112/dev14-brief.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/qgate.bundle` | 11.82 KiB | `70d0bc366437` | DELETE-OK | 1 por patch-id, p. ej. `70d0bc366437` → `c89351cb33bd` | `wave4/merge/qgate-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/rmtri7.bundle` | 1.70 KiB | `f851800a2198` | DELETE-OK | 2 por patch-id, p. ej. `f851800a2198` → `bd798062dd4d` | `wave4/merge/rmtri7-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/next1112/fs_readme/fs-readme-final.bundle` | 5.48 KiB | `7a997a431e74` | DELETE-OK | 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/drop_dsglm.bundle` | 10.11 KiB | `2608cc3d1b0f` | DELETE-OK | 3 por patch-id, p. ej. `2608cc3d1b0f` → `4d91867b938a` | `wave4/mergedrop_dsglm-REPORT.md` y coord |
| `D:/tmp/drsweep.bundle` | 6.03 KiB | `f8bcfe66cdc6` | DELETE-OK | 1 por patch-id, p. ej. `f8bcfe66cdc6` → `424e77ee04bb` | `wave4/merge/drsweep-REPORT.md`, `wave4/next1112/integ16b-STATE.md` |
| `D:/tmp/dx_fuse.bundle` | 16.80 KiB | `ba389661aad8` | DELETE-OK | 1 por patch-id, p. ej. `ba389661aad8` → `bf5596f47c26` | `wave4/mergedx_fuse-REPORT.md` y coord |
| `D:/tmp/hy4dec.bundle` | 11.17 KiB | `9285b0ae198e` | DELETE-OK | 2 por patch-id, p. ej. `9285b0ae198e` → `c8a2acf6c50b` | `wave4/mergehy4dec-REPORT.md` y coord |
| `D:/tmp/ih.bundle` | 2.59 KiB | `855497edaf25` | DELETE-OK | 1 por patch-id, p. ej. `855497edaf25` → `e0ee9c647d80` | Sin mención localizada |
| `D:/tmp/integ16b-ciruchk.bundle` | 6.40 KiB | `70247f33f644` | DELETE-OK | 2 por patch-id, p. ej. `70247f33f644` → `e153cd76d4a5` | `wave4/next1112/integ16b-REPORT.md` |
| `D:/tmp/lint16.bundle` | 2.97 KiB | `a3451237a5ff` | DELETE-OK | Todas las puntas alcanzables en la base | Sin mención localizada |
| `D:/tmp/lv_nemo.bundle` | 4.52 KiB | `1190ecd6ca97` | DELETE-OK | 1 por patch-id, p. ej. `1190ecd6ca97` → `1e9ee089b7a4` | `wave4/mergelv_nemo-REPORT.md`, `wave4/next1112/integ16b-STATE.md` y coord |
| `D:/tmp/lv_pair.bundle` | 4.11 KiB | `291db9475b55` | DELETE-OK | 1 por patch-id, p. ej. `291db9475b55` → `52d1fcd8d170` | `wave4/mergelv_pair-REPORT.md`, `wave4/next1112/integ16b-STATE.md` |
| `D:/tmp/lv_qf.bundle` | 3.17 KiB | `36a9981a0f08` | DELETE-OK | 1 por patch-id, p. ej. `36a9981a0f08` → `3d12196e3b6a` | `wave4/mergelv_qf-REPORT.md`, `wave4/next1112/integ16b-STATE.md` |
| `D:/tmp/qpipe.bundle` | 5.61 KiB | `9fbb5f698a28` | DELETE-OK | 1 por patch-id, p. ej. `9fbb5f698a28` → `5ac26ceaba22` | `wave4/merge/qpipe-REPORT.md`, `wave4/merge/qpipe2-task.md`, `wave4/merge/qpipe3-task.md` (+2) |
| `D:/tmp/retire_a.bundle` | 7.49 KiB | `50bf6c0cf39a` | DELETE-OK | 7 por patch-id, p. ej. `50bf6c0cf39a` → `a61d271285ee` | `wave4/mergeretire_a-REPORT.md` |
| `D:/tmp/retire_b.bundle` | 15.61 KiB | `597af3a10694` | DELETE-OK | 7 por patch-id, p. ej. `597af3a10694` → `dac7f8c7fabc` | `wave4/merge-retire_b-REPORT.md` |
| `D:/tmp/shortpf-shared.bundle` | 6.73 KiB | `c7360bb5b8f0` | DELETE-OK | 2 por patch-id, p. ej. `c7360bb5b8f0` → `99b574ed6c01` | `wave4/merge/shortpf-REPORT.md`, `wave4/next1112/integ16b-STATE.md` y coord |
| `D:/tmp/shortpf.bundle` | 4.17 KiB | `1e43951aa4cd` | DELETE-OK | 1 por patch-id, p. ej. `1e43951aa4cd` → `86e95f508cfd` | `wave4/merge/shortpf-REPORT.md` |
| `D:/tmp/tmafix.bundle` | 3.83 KiB | `09f083530d39` | DELETE-OK | 1 por patch-id, p. ej. `09f083530d39` → `f7dc9961a4f9` | `wave4/merge/tmafix-REPORT.md` |
| `D:/tmp/brfold2.bundle` | 11.04 KiB | `7a5b799a873c` | KEEP | 1 fuera de main y READY. Fold ink_fs/tiers: allow an explicit block drafter in Inkling serving `7a5b799a873c`. 2 por patch-id, p. ej. `ef457de71f19` → `5b3a7444f08f` | `wave4/merge/brfold2-REPORT.md` |
| `D:/tmp/brfold4.bundle` | 42.27 KiB | `ffaa473e26a7` | KEEP | 2 fuera de main y READY. Group Qwen HIP slot recurrence in the shared launcher (ms_kern/hip) `0b71d00cfd71`. 1 por patch-id, p. ej. `ffaa473e26a7` → `9e0b4bfce81e` | `wave4/mergebrfold4-REPORT.md` y coord |
| `D:/tmp/bx_cuda.bundle` | 39.62 KiB | `23a3cb6d1f16` | KEEP | 3 fuera de main y READY. gemma4: share prefill group admission across packed routes `f5b4302d14f7`. 6 por patch-id, p. ej. `23a3cb6d1f16` → `4a9ca2da8c90` | `wave4/mergebx_cuda-REPORT.md` |
| `D:/tmp/bx_ernie.bundle` | 55.15 KiB | `d28d1ef7dc76` | KEEP | 3 fuera de main y READY. Serve ERNIE HIP cohorts on one node and the layer pair `d28d1ef7dc76`. 3 por patch-id, p. ej. `c1e3f4c28d20` → `effb08c47cb6` | Sin mención localizada |
| `D:/tmp/cfgdef.bundle` | 24.49 KiB | `7e61c801b33d` | KEEP | 1 fuera de main y READY. port ink_beat e728429896: optimizations.json Inkling drafter selector row names the sibling drafter form `f600d6fe38af`. 2 por patch-id, p. ej. `7e61c801b33d` → `41bb174691a9` | `wave4/merge/cfgdef-REPORT.md` |
| `D:/tmp/cluster-opus-spec/archive/branches-1119/all-unmerged.bundle` | 21.54 MiB | — | KEEP | Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional-locks', '--git-dir=/tmp/wt_inventory-data/repo.git', 'bundle', 'list- | `wave4/merge/br_x-scratch/coord.txt`, `wave4/next1112/REIMPL-1119.md`, `wave4/next1112/br_clean-REPORT.md` (+6) y coord |
| `D:/tmp/cluster-opus-spec/archive/branches-1119/remote-deleted.bundle` | 3.13 MiB | `0061d03b19e1`, `04b6c3e6d9ca`, `06ac711331b1` (+137) | KEEP | 1339 fuera de main y READY. Model residency: registration prefault docs and neutral lever source `6c6dd0962449`. 13 por patch-id, p. ej. `d6b5da21047a` → `38a5237e8208`. 20 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt`, `wave4/next1112/br_clean-REPORT.md`, `wave4/next1112/br_clean2/coord-1119-1120.txt` y coord |
| `D:/tmp/cluster-opus-spec/ready-epilogue/ready-epilogue.bundle` | 10.52 KiB | `80a8455897af` | KEEP | 504 fuera de main y READY. Fuse opt-in attention ready publication into Q8 epilogues `80a8455897af` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/allon/allon-ds41.bundle` | 18.71 MiB | `24ab1f30c27d` | KEEP | 54 fuera de main y READY. ds41 Engram f16 prefill tests: tile and fma-off FAST compares also accept any NaN payload (same NaN class) `24ab1f30c27d` | `wave4/allon/ds41-report.md`, `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/allon/allon-glm.bundle` | 263.48 KiB | `d83a0d236a12` | KEEP | 48 fuera de main y READY. GLM serve: initialise every EngineOps member (prefix state and the arbiter's lookup context) `d83a0d236a12`. 1 por árbol Git idéntico | `wave4/allon/glm-report.md`, `wave4/allon/tickets/README.md`, `wave4/allon1112/inv-glm.md` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/allon/allon-minimax.bundle` | 210.17 KiB | `d66795a6f8c7` | KEEP | 33 fuera de main y READY. docs: MiniMax all-on profile `d66795a6f8c7`. 1 por árbol Git idéntico | `wave4/allon/minimax-report.md`, `wave4/allon/tickets/README.md`, `wave4/allon1112/inv-minimax.md` (+2) y coord |
| `D:/tmp/cluster-opus-spec/wave4/allon/allon-nemotron.bundle` | 161.85 KiB | `b83b1fea6829` | KEEP | 34 fuera de main y READY. gemma4 CLIs: witness line 'gemma4 auto-prefill identity <X>' (recorded by the qualification runner) `e3fc683c47d2`. 1 por patch-id, p. ej. `dda92e817af1` → `1ffcbeb2b979` | `wave4/allon/nemotron-report.md`, `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/allon/allon-qwen.bundle` | 607.79 KiB | `9ecf0edd494f` | KEEP | 71 fuera de main y READY. Qwen prefill MoE: tier and tile64-remainder down kernels declare RouteI8=false and route_top_k for the shared down body `9ecf0edd494f`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | `wave4/allon/qwen-report.md`, `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/amdprefill/amd-prefill.bundle` | 17.85 KiB | `1361d020c6cb` | KEEP | 513 fuera de main y READY. Add opt-in AMD prefill prototypes and strict quality diagnostics `1361d020c6cb` | `wave4/amdprefill/report.md` |
| `D:/tmp/cluster-opus-spec/wave4/amdprefill/base.bundle` | 7.34 MiB | `57e5d9480e74` | KEEP | 512 fuera de main y READY. Merge ds41/ready-epilogue 80a84558 (codex-readyepi: o_b ready publication fused into the Q8 / packed / RN epilogues STRIX_DS41_OB_READY_EPILOGUE=1, reads-only consumer add STRIX_DS41_READY_READS_ONLY=1; off; needs STRIX_DIST_STAGED_READY_BYTES) into integrate/ds41 (P17.9) `57e5d9480e74` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/amdprefill/v2/amd-prefill-v2.bundle` | 29.19 KiB | `c7064c198579` | KEEP | 514 fuera de main y READY. AMD prefill v2: exact tall Q8_0 x A8 dense form, precision diagnostics and selector `c7064c198579` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/attnslab/attnslab.bundle` | 10.61 KiB | `246ffecb521a` | KEEP | 513 fuera de main y READY. Add opt-in exact DeepSeek prefill slab and tile policies `246ffecb521a` | `wave4/attnslab/report.md` |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-full.bundle` | 13.25 MiB | `ba06cb8e4742` | KEEP | Pack del bundle sin correspondencia inequívoca en el almacén verificado | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-top.bundle` | 7.33 MiB | `ba06cb8e4742` | KEEP | Pack del bundle sin correspondencia inequívoca en el almacén verificado | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-top2.bundle` | 7.34 MiB | `9ff2bd530725` | KEEP | 1433 fuera de main y READY. bench: Qwen prefill uses the measured production recipe; robust local teardown `9ff2bd530725`. 2 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-top3.bundle` | 75.24 KiB | `d99342a36b9a` | KEEP | 3 fuera de main y READY. bench: follow the defaults-on engines; record their effective configuration `d99342a36b9a` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-top4.bundle` | 87.16 KiB | `e0eb62b3cc37` | KEEP | 6 fuera de main y READY. bench: Qwen plain auto-prefill route and RTX inspection/baseline `e0eb62b3cc37` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit.bundle` | 60.74 KiB | `ba06cb8e4742` | KEEP | Pack del bundle sin correspondencia inequívoca en el almacén verificado | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_758crash.bundle` | 4.73 KiB | `687b6bcf5e65` | KEEP | 1 fuera de main y READY. qwen: join each cohort shared expert before combine `687b6bcf5e65` | `wave4/codex/cx_758crash-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_758http.bundle` | 2.12 KiB | `e3fa3452365b` | KEEP | 1 fuera de main y READY. Fix HIP cohort combine admission for detached experts `e3fa3452365b` | `wave4/codex/cx_758http-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_758prefill.bundle` | 4.13 KiB | `41f1f4cab38a` | KEEP | 1 fuera de main y READY. docs(qwen): select batched prefill in the explicit MTP serving recipe `41f1f4cab38a` | `wave4/codex/cx_758prefill-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_sampler2.bundle` | 5.92 KiB | `bae39a3d385d` | KEEP | 3 fuera de main y READY. sampler: cut shared host row passes and expose serial filters `bae39a3d385d` | `wave4/codex/cx_sampler2-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/dsattn/artifacts/engine-attn-waste.bundle` | 40.39 KiB | `02baeeecc9fe` | KEEP | 537 fuera de main y READY. Turn STRIX_DS41_IDX_DIRECT, STRIX_DS41_IDX_CAND_FILTER and STRIX_DS41_ATTN_SEG_HPW on by default `02baeeecc9fe` | `wave4/dsattn/report.md`, `wave4/merge/br_x-scratch/coord.txt`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/dsfast/ds41-fast-engram-f16.bundle` | 31.33 KiB | `6b621b79d4c1` | KEEP | 3 fuera de main y READY. MiniMax route source receipt: CMakeLists.txt fingerprint after DeepSeek test targets `6b621b79d4c1` | `wave4/dsfast/port-report.md`, `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/denserows-ready-d0f869f46.bundle` | 7.38 KiB | `d0f869f46ead` | KEEP | 1 fuera de main y READY. GLM prefill: dense rows v2 (8 x 4 chains per thread, 32- / 64-column tiles, packed weight loads), same per-output ascending fmaf chain; default on, STRIX_GLM_PF_DENSE_ROWS=1 restores v1 `d0f869f46ead` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-p13.bundle` | 1.16 MiB | `2836e24a1d21` | KEEP | 31 fuera de main y READY. GLM serve: a prompt waiting for its RTX state does not hold the admission `2836e24a1d21` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-p13m.bundle` | 63.62 KiB | `780b750a3697` | KEEP | 8 fuera de main y READY. GLM serve: validate --import-gate before the follower dispatch, pin the reserved and Hello offsets `780b750a3697` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-rb1-74b00f0d4.bundle` | 15.98 KiB | `74b00f0d44eb` | KEEP | 2 fuera de main y READY. glm prefill: dense_rows v3 for the grouped KDA and indexer row passes `74b00f0d44eb` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-rb2-7ff694a03.bundle` | 17.77 KiB | `7ff694a03f6d` | KEEP | 1 fuera de main y READY. GLM prefill: TP2 partial sum on load in the fused mHC expand, dense rows v3 `7ff694a03f6d` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-ready.bundle` | 636.39 KiB | `305983c9a49f` | KEEP | 1 fuera de main y READY. GLM: native tokenizer and chat template, strix-glm5-serve TP2 server `305983c9a49f`. 1 por patch-id, p. ej. `c4c227f6fa0e` → `5314a2de71c8` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-serve.bundle` | 1.13 MiB | `8e0c0b712338` | KEEP | 23 fuera de main y READY. GLM serve: steady-state window in the self-test `8e0c0b712338` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/kdapack-cat-87f85edff.bundle` | 1.57 KiB | `87f85edffa92` | KEEP | 2 fuera de main y READY. docs: catalog entry for the GLM prefill KDA packed q/k/v writes `87f85edffa92` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/kdapack-ready-9c4873916.bundle` | 1.55 KiB | `9c4873916696` | KEEP | 1 fuera de main y READY. GLM prefill: KDA q/k/v projections write the packed [R][q &#124; k &#124; v] layout directly (exact linears, same bits); STRIX_GLM_PF_KDA_PACK=1 restores the pack `9c4873916696` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/mixnorm-554fbbc38.bundle` | 5.47 KiB | `554fbbc38cda` | KEEP | 1 fuera de main y READY. GLM prefill: fuse the mHC mix collapse with the RMSNorm tail `554fbbc38cda` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/mixnorm-dbf6e1c13.bundle` | 6.05 KiB | `dbf6e1c13b01` | KEEP | 1 fuera de main y READY. GLM prefill: fuse the mHC mix collapse with the RMSNorm tail `dbf6e1c13b01` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/mixnorm-e913c60d0.bundle` | 5.46 KiB | `e913c60d0e70` | KEEP | 1 fuera de main y READY. GLM prefill: fuse the mHC mix collapse with the RMSNorm tail `e913c60d0e70` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/mla-gemm-v3-ready-509f9dfec.bundle` | 7.89 KiB | `509f9dfec576` | KEEP | 1 fuera de main y READY. GLM prefill: MLA absorb / out GEMM v3 (128x128 VALU tiles, same FMA chains); STRIX_GLM_PF_MLA_GEMM=2 restores v2 `509f9dfec576` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/pcserve-ready-b9e30ecb7.bundle` | 14.19 KiB | `b9e30ecb7f24` | KEEP | 1 fuera de main y READY. GLM serve: exact prompt-prefix state cache, default on (4 GiB per rank, --prefix-cache-gib 0 = off) `b9e30ecb7f24` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/glmpfx/glm-pfx.bundle` | 18.46 MiB | `416eb447cac9` | KEEP | 59 fuera de main y READY. GLM ALLON: KDA prefill overlap OFF (its side stream exists only for TierB::wmma; ALLON runs TierB::gemv, so it was inert) `416eb447cac9`. 1 por árbol Git idéntico | `wave4/glmpfx/report.md`, `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/allon-glm-1109.bundle` | 62.99 KiB | `b67072a82d57` | KEEP | 18 fuera de main y READY. GLM prefill: AUX_COMBINE default on (bitwise; -0.13 s at 8K in the all-on leave-one-out); =0 restores the old path `b67072a82d57` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/allon-mm-1109.bundle` | 76.12 KiB | `4dfac01d8ae0` | KEEP | 9 fuera de main y READY. Merge branch 'dist/probe-deadline-variants' into allon/mm-1109 `4dfac01d8ae0`. 1 por patch-id, p. ej. `9f341783f0bb` → `5734a1f47670` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-device-profile.bundle` | 264.51 KiB | `a94aa5e4a019` | KEEP | 36 fuera de main y READY. hardware layer 1: capability macros (hip_arch_caps.hpp) replace the __gfx1151__ guards; STRIX_HIP_ARCHS build target list (default gfx1151); DeviceProfile probe behind --print-device-profile `a94aa5e4a019` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-graph-s1-glm.bundle` | 255.89 KiB | `ee5700ecae90` | KEEP | 37 fuera de main y READY. arch step 1: --print-model-graph finds the description via STRIX_GLM_MODEL_DESCRIPTION and counts MTP tensors from mtp.safetensors (device: layer-count mismatch 45 vs 46) `ee5700ecae90` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-graph-s2-ds41.bundle` | 276.42 KiB | `8ffc4fbe2ef2` | KEEP | 38 fuera de main y READY. arch step 2: DS41 adapter onto the model graph + common plan vocabulary (src/model_graph/plan.hpp) projected from the existing DS41 decode plan; opt-in --print-plan + plan/graph consistency (execution unchanged) `8ffc4fbe2ef2` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-graph-s3-qwen.bundle` | 293.70 KiB | `fcf00bc3ff49` | KEEP | 39 fuera de main y READY. arch step 3: Qwen adapter onto the model graph (GDN/QSA cadence, PLE, HC, routed+shared experts, MTP attachment) + serial decode plan projection; opt-in --print-model-graph/--print-plan (execution unchanged) `fcf00bc3ff49` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-graph-s4-minimax.bundle` | 326.98 KiB | `2f0452097915` | KEEP | 40 fuera de main y READY. arch step 4: MiniMax adapter onto the model graph + declarative plan projection; opt-in --print-model-graph/--print-plan in rank and serve apps (execution unchanged); docs/architecture/minimax-model-graph.md `2f0452097915` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-ops-rmsnorm.bundle` | 325.65 KiB | `4ca7da2ddc43` | KEEP | 42 fuera de main y READY. ops rmsnorm: identity test allows the four new module files (runs on the committed tree) `4ca7da2ddc43` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-borrowed-transport.bundle` | 5.59 KiB | `a201fa1eaa58` | KEEP | 2 fuera de main y READY. tests: BorrowedTransport forwarding host test `a201fa1eaa58` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-dist-probe-deadline-variants.bundle` | 3.95 KiB | `d072523595f7` | KEEP | 1 fuera de main y READY. dist: bounded USB4 probe I/O deadline; GLM pf variant env validated (requested/resolved) `d072523595f7` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-glm-pf-scratch-route.bundle` | 19.97 KiB | `ab5a5e5be5f8` | KEEP | 5 fuera de main y READY. GLM pf memory auto: admission includes layout-independent install/staging bytes; fall through on install refusal `ab5a5e5be5f8` | `wave4/prmerge/device-queue-1109.md` |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-glm-trellis-dedup.bundle` | 3.60 KiB | `a9e0d7308fea` | KEEP | 1 fuera de main y READY. GLM trellis device: thin adapter onto the shared moe_core EXL3 trellis primitives (audit A3; bodies byte-identical) `a9e0d7308fea` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-minimax-load-index-route.bundle` | 5.69 KiB | `62401cfe2684` | KEEP | 2 fuera de main y READY. build: register the new host tests / include paths (CMake part of the previous commits) `62401cfe2684` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-xport-minimax-caps-metric.bundle` | 8.29 KiB | `80e0459d4655` | KEEP | 2 fuera de main y READY. build: register the new host tests / include paths (CMake part of the previous commits) `80e0459d4655` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-moe-r1sched.bundle` | 144.18 KiB | `5762c0c4b268` | KEEP | 18 fuera de main y READY. DS41: opt-in R1 routed-expert schedule (STRIX_DS41_MOE_R1_SCHED=1): next-row code/scale loads issued before consuming the current row, same arithmetic `5762c0c4b268` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-oa-fused.bundle` | 150.05 KiB | `e8a239e97c8a` | KEEP | 18 fuera de main y READY. DS41: opt-in STRIX_DS41_OA_FUSED=1 split-transform O-a R=1 route (default off; owner geometry analysis) `e8a239e97c8a` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-proj-eff.bundle` | 145.31 KiB | `f84a40f5c552` | KEEP | 18 fuera de main y READY. DS41: opt-in STRIX_DS41_PROJ_EFF=1 projection bandwidth variant (same dot/reduction order) + projection byte-floor table, fixture and microbench `f84a40f5c552` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-startup-ready.bundle` | 149.01 KiB | `52e4c7acd14a` | KEEP | 18 fuera de main y READY. DS41: startup readiness phase before the first decode step (both ranks loaded, pools touched, active route warmed on disposable state, readiness exchange); STRIX_DS41_STARTUP_READY=0 = old order; phase records `52e4c7acd14a` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-trellis-r1.bundle` | 151.55 KiB | `c001b0e89c9f` | KEEP | 18 fuera de main y READY. DS41: opt-in STRIX_DS41_TRELLIS_R1=1 (K4 R1 Q-a/KV trellis route), projection byte-floor table, why R1_SCHED lost `c001b0e89c9f` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-dec-graph-defon.bundle` | 17.03 KiB | `b3903e8f5fc4` | KEEP | 4 fuera de main y READY. GLM decode graphs: resolved-layout admission contract, ordered replay hint, eager priming, STRIX_GLM_DEC_GRAPH_STATS counters `b3903e8f5fc4` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-dec-graph2.bundle` | 354.49 KiB | `73a6bc6e97b3` | KEEP | 45 fuera de main y READY. GLM decode: MOE_GRAPH and GRAPH_ISLANDS default ON (device: exact, 39.78 -> 39.07 ms/token at 8K); =0 turns each off `73a6bc6e97b3` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-dec-study.bundle` | 340.69 KiB | `9ef9e8cd9421` | KEEP | 43 fuera de main y READY. GLM decode: opt-in STRIX_GLM_DEC_MOE_GRAPH=1 - capture/replay the existing single-row expert kernels (shared src/moe_core launch graph), byte-floor study `9ef9e8cd9421` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-defon-bisect-72285e8c0.bundle` | 13.57 KiB | `64f5b23ee3c4` | KEEP | 3 fuera de main y READY. GLM decode: MOE_GRAPH and GRAPH_ISLANDS default ON (device: exact, 39.78 -> 39.07 ms/token at 8K); =0 turns each off `64f5b23ee3c4` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-defon-bisect-9e0df23e2.bundle` | 13.63 KiB | `a8ac65a6fe6b` | KEEP | 3 fuera de main y READY. GLM decode: opt-in STRIX_GLM_DEC_GRAPH_ISLANDS=1 - per-layer graph islands (attention/KDA, DSA, FFN/MoE) between exchanges on the shared moe_core launch graph, eager fallback on shape change `f73ee22967a5` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-decode.bundle` | 18.46 MiB | `58023f909dcc` | KEEP | 60 fuera de main y READY. GLM fix (decode): see REPORT.md (Sol fix run on the leveraudit review BUGs) `58023f909dcc`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-fnbf16.bundle` | 18.52 MiB | `8fa141db5c96` | KEEP | 60 fuera de main y READY. GLM fix (fnbf16): see REPORT.md (leveraudit Sol HIGH fix run) `8fa141db5c96`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-gemmf16.bundle` | 18.47 MiB | `f9195ca8c65e` | KEEP | 62 fuera de main y READY. GLM fix (gemmf16): see REPORT.md (Sol medium run on device receipts: pfmeas host-block / gemm f16 A traffic) `f9195ca8c65e`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-hcchunk.bundle` | 18.57 MiB | `599490e635c8` | KEEP | 60 fuera de main y READY. GLM fix (hcchunk): see REPORT.md (leveraudit Sol HIGH fix run) `599490e635c8`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-kda.bundle` | 18.54 MiB | `63a338041822` | KEEP | 61 fuera de main y READY. glm prefill: STRIX_GLM_PF_KDA_QKV_FUSED=1 fuses KDA q/k/v into one input transform + one grouped WMMA launch `63a338041822`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-kdaoverlap.bundle` | 18.50 MiB | `656d46177b3b` | KEEP | 60 fuera de main y READY. GLM fix (kdaoverlap): see REPORT.md (leveraudit Sol HIGH fix run) `656d46177b3b`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-kstage64.bundle` | 18.54 MiB | `49572e82aba4` | KEEP | 61 fuera de main y READY. GLM mHC chain KSTAGE=66: one 64-k LDS allocation, both halves primed, k+64 prefetched in registers (same bits as 32) `49572e82aba4`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-mla.bundle` | 18.54 MiB | `63b2f3bd275d` | KEEP | 60 fuera de main y READY. GLM pf MLA: scores_v 32 tile32 (two 16-token tiles per barrier phase, bitwise to v31), STRIX_GLM_PF_MLA_TILE32=1 default OFF `63b2f3bd275d`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-mlapair.bundle` | 18.54 MiB | `5725d9b2a589` | KEEP | 60 fuera de main y READY. GLM FAST MLA_PAIR: one CTA gathers the union of two rows' latent lists once (per-row bitwise to MLA_PIPE) `5725d9b2a589`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-mlapipe2.bundle` | 18.46 MiB | `efa1ebae90e9` | KEEP | 60 fuera de main y READY. GLM FAST MLA PIPE=2: same arithmetic as PIPE=1 with 34 KB LDS (token ids read with the prefetch, part/pb aliased onto lat): 3 CTAs per WGP instead of 2 `efa1ebae90e9`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-moe.bundle` | 18.43 MiB | `fc2a25c81cf2` | KEEP | 60 fuera de main y READY. glm prefill: STRIX_GLM_PF_MOE_STAGE_FOLD=1 folds WMMA stage partials into one chain `fc2a25c81cf2`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-mtpserve.bundle` | 18.51 MiB | `d0b1b492185e` | KEEP | 60 fuera de main y READY. GLM fix (mtpserve): see REPORT.md (Sol fix run on the leveraudit review BUGs) `d0b1b492185e`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-pfmeas.bundle` | 18.47 MiB | `3a73510034cf` | KEEP | 60 fuera de main y READY. GLM fix (pfmeas): see REPORT.md (Sol fix run on the leveraudit review BUGs) `3a73510034cf`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-stream.bundle` | 18.54 MiB | `7bba44ca7479` | KEEP | 65 fuera de main y READY. Drop host build artifacts accidentally committed in round 3 (files kept on disk) `7bba44ca7479`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-x3.bundle` | 18.49 MiB | `e18612e68dc9` | KEEP | 60 fuera de main y READY. glm prefill: STRIX_GLM_PF_X_STAGE_FOLD=1 dense core-5 stage Fold (default off, bitwise) `e18612e68dc9`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt`, `wave4/specs/brief.md.log` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-xchf16.bundle` | 8.09 KiB | `604cad5d6d12` | KEEP | 63 fuera de main y READY. GLM prefill: FAST half-width TP2 exchange (STRIX_GLM_PF_XCH_HALF=0&#124;f16&#124;bf16, identity glm-pf-xch16-v1) `604cad5d6d12`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt`, `wave4/specs/brief.md.3.log`, `wave4/specs/notes.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-xhost.bundle` | 18.56 MiB | `07349cfd668e` | KEEP | 61 fuera de main y READY. GLM fix (xhost): see REPORT.md (Sol medium run on device receipts: pfmeas host-block / gemm f16 A traffic) `07349cfd668e`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-xport.bundle` | 18.55 MiB | `ba15bc080568` | KEEP | 60 fuera de main y READY. GLM fix (xport): see REPORT.md (Sol fix run on the leveraudit review BUGs) `ba15bc080568`. 1 por árbol Git idéntico | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-kvshard-budgetline.bundle` | 4.08 KiB | `d96866f9a33f` | KEEP | 1 fuera de main y READY. GLM kv-shard: per-rank kv-budget startup line + session-save layout note `2cc9360e51f6`. 1 por árbol Git idéntico | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-pf-auxfuse.bundle` | 10.55 KiB | `be819bca5379` | KEEP | 2 fuera de main y READY. build: register the new host tests / include paths (CMake part of the previous commits) `be819bca5379` | `wave4/prmerge/device-queue-1109.md` |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-pf-mlawmma.bundle` | 11.75 KiB | `85aa3d8d9b36` | KEEP | 3 fuera de main y READY. build: register the new host tests / include paths (CMake part of the previous commits) `85aa3d8d9b36` | `wave4/prmerge/device-queue-1109.md` |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-pf-seqpar.bundle` | 24.95 KiB | `cda57c5116ff` | KEEP | 7 fuera de main y READY. GLM seqpar auto: fix split string literal in the decline message `cda57c5116ff` | `wave4/prmerge/device-queue-1109.md` |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-pf-ws-bound.bundle` | 258.30 KiB | `84de2cbada19` | KEEP | 35 fuera de main y READY. GLM prefill admission: startup and post-load use one prefill_budget/admit_prefill_bytes with the selected rows and tier (startup no longer books the GEMV-geometry workspace) `84de2cbada19` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/integ-qwen-iq2.bundle` | 6.55 MiB | `3d25a8d267f4` | KEEP | 113 fuera de main y READY. Qwen IQ2 reuse cleanup: BF16 HC routes and the serial-order experiment deleted (widening is the only mixed BF16 path); Q6_K tile-16/32 is an instantiation of the existing dense A8 WMMA rows kernel (DenseA8WmmaQ6K format policy) `3d25a8d267f4`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | `wave4/digest/digest.md`, `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mm-dec-study.bundle` | 350.02 KiB | `d75dbc288e2f` | KEEP | 44 fuera de main y READY. MiniMax decode: INDEX_SUBWAVE default ON (device: exact, 44.72 -> 44.18 ms/token); =0 turns it off `d75dbc288e2f` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mm-pf-inblock.bundle` | 12.61 KiB | `6aa0f4379e44` | KEEP | 4 fuera de main y READY. MiniMax prefill: MSA mode 10 (in-block loop) default `6aa0f4379e44` | `wave4/prmerge/device-queue-1109.md` |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mm-pf-moe-tails.bundle` | 18.09 KiB | `ca3d735012a3` | KEEP | 5 fuera de main y READY. build: register the new host tests / include paths (CMake part of the previous commits) `ca3d735012a3` | `wave4/digest/digest.md`, `wave4/merge/br_x-scratch/coord.txt`, `wave4/prmerge/device-queue-1109.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mm-pf-msa-fast.bundle` | 32.68 KiB | `6cc8ee172e48` | KEEP | 3 fuera de main y READY. MiniMax FAST MSA: int shuffle distance (strict -Wsign-conversion) `6cc8ee172e48` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s3.bundle` | 198.79 KiB | `ca8f887b414f` | KEEP | 25 fuera de main y READY. kv-shard S3: Channel adapter for query/partial exchange + host fixture; GLM KV_SHARD=1 fails closed until S4 `ca8f887b414f` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s4.bundle` | 259.54 KiB | `fabd45566405` | KEEP | 35 fuera de main y READY. kv-shard S4 speed: DSA queries+score keys and partials over the shared Xfer Channel (device-ready, no host vectors), local partial overlapped with the receive; decode Xfer re-enabled with sharding; KV_SHARD=auto by memory regime `fabd45566405` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s4b.bundle` | 288.13 KiB | `9cb12d9ca4d2` | KEEP | 37 fuera de main y READY. kv-shard: partial kernel rewritten on the replicated MLA lane/LDS structure (was one 512-thread block per head, serial over tokens); TP reductions back on the faster communicator path under sharding `9cb12d9ca4d2` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s4c.bundle` | 300.40 KiB | `e5f733467099` | KEEP | 40 fuera de main y READY. kv-shard s4c: defaults test expects Xfer under sharding `e5f733467099` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s5b.bundle` | 20.08 KiB | `f88f8647eee3` | KEEP | 53 fuera de main y READY. docs: kv-sharding guide with S5 8K/64K prefill timings `f88f8647eee3` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core1.bundle` | 156.10 KiB | `c32ae3b4aa0c` | KEEP | 22 fuera de main y READY. moe-core: same-directory include inside src/moe_core `c32ae3b4aa0c` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core2.bundle` | 169.38 KiB | `db399b21ad37` | KEEP | 25 fuera de main y READY. moe-core: same-directory include in one_split_prefill.hpp `db399b21ad37` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core3.bundle` | 183.61 KiB | `9dd6ce505028` | KEEP | 28 fuera de main y READY. moe-core step 3: strict fixes (unsigned/size_t literals in decode.hpp forwarding, maybe_unused kDownSplits) `9dd6ce505028` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core4.bundle` | 203.62 KiB | `be983f004e4b` | KEEP | 32 fuera de main y READY. moe-core step 4: identity test normalises QwenKDecodeOps:: and compares adapters with the fixed step-3 tip `be983f004e4b` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core5.bundle` | 242.07 KiB | `cb5fe2911454` | KEEP | 33 fuera de main y READY. moe-core step 5: DS41 prefill MoE (IQ2_XXS gate/up, Q2_K down) onto the shared grouped core via DS41 traits; integer decoders in src/moe_core `cb5fe2911454` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core6.bundle` | 242.01 KiB | `815b9f6cf1e5` | KEEP | 35 fuera de main y READY. moe-core step 5: DS41 prefill MoE (IQ2_XXS gate/up, Q2_K down) onto the shared grouped core via DS41 traits; integer decoders in src/moe_core `cb5fe2911454` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-backend-glmxfer.bundle` | 16.79 KiB | `0798c5fedc62` | KEEP | 8 fuera de main y READY. xport step 4b: add missing TransportBackend header and its test `0798c5fedc62` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-backend-mmxfer.bundle` | 64.46 KiB | `0c3638ccbc41` | KEEP | 10 fuera de main y READY. xport step 4c: rename local ticket to xticket (-Wshadow vs Impl::ticket) `0c3638ccbc41` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-backend.bundle` | 9.13 KiB | `d4c9288d5c50` | KEEP | 6 fuera de main y READY. xport step 4a: rename backend Publish struct to PublishHow `d4c9288d5c50` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-comm.bundle` | 12.73 KiB | `188046b27767` | KEEP | 4 fuera de main y READY. xport step 3: GLM CommExchange onto channel-owned staging slots `188046b27767` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-core.bundle` | 10.01 KiB | `ef8137bb7178` | KEEP | 1 fuera de main y READY. xport: extract TP2 Channel core from glm_xfer (step 1) `ef8137bb7178` | `wave4/digest/digest.md`, `wave4/merge/br_x-scratch/coord.txt`, `wave4/specs/brief.md.5.log` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-argmax.bundle` | 71.32 KiB | `c5bf0664cfbd` | KEEP | 11 fuera de main y READY. xport step 4d: DS41 pair decode argmax via CommunicatorBackend adapter `c5bf0664cfbd` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-batchhalf.bundle` | 107.46 KiB | `d6c593329e57` | KEEP | 17 fuera de main y READY. xport step 4j: DS41 pair batch half_sum via the ds41 adapter `d6c593329e57` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-batchraw.bundle` | 103.14 KiB | `3d8b420b5d4a` | KEEP | 16 fuera de main y READY. xport step 4i: DS41 pair batch raw_slots via the ds41 adapter (nine sites) `3d8b420b5d4a` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-halfsum.bundle` | 78.53 KiB | `837c3c99abcb` | KEEP | 12 fuera de main y READY. xport step 4e: DS41 pair decode half_sum via the ds41 adapter `837c3c99abcb` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-pfhalf.bundle` | 98.52 KiB | `4eb38748f79d` | KEEP | 15 fuera de main y READY. xport step 4h: DS41 pair prefill half_sum via the ds41 adapter `4eb38748f79d` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-pfraw.bundle` | 92.30 KiB | `1c05d9f7dc7b` | KEEP | 14 fuera de main y READY. xport step 4g: DS41 pair prefill raw_slots via the ds41 adapter `1c05d9f7dc7b` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-rawslots.bundle` | 86.86 KiB | `3524bf7046b4` | KEEP | 13 fuera de main y READY. xport step 4f: DS41 pair decode raw_slots via the ds41 adapter `3524bf7046b4` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-minimax.bundle` | 8.00 KiB | `3e7e522f47e6` | KEEP | 3 fuera de main y READY. xport step 2: forward-declare MiniMax Exchanger as Channel<MinimaxTraits> alias `3e7e522f47e6` | `wave4/digest/digest.md`, `wave4/merge/br_x-scratch/coord.txt`, `wave4/specs/brief.md.6.log` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-mm-pfx.bundle` | 141.80 KiB | `a570b038f78c` | KEEP | 19 fuera de main y READY. xport step 5: rename local pf_ticket (-Wshadow vs Engine::Impl::pf_ticket) `a570b038f78c` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/moecore-dec-issue.bundle` | 342.17 KiB | `456422535aaa` | KEEP | 43 fuera de main y READY. moe_core decode: opt-in STRIX_MOE_DEC_SCHED=act-lookahead (load the next tile's activation pair before consuming the current one) in the shared Decode schedule, GLM + MiniMax `456422535aaa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/nemo-fix-a8.bundle` | 18.35 MiB | `9648ae95b443` | KEEP | 35 fuera de main y READY. gemma4 FAST decode at C1: A8 schedule and f2 split fixes (see REPORT.md, leveraudit Sol HIGH fix run) `9648ae95b443`. 1 por patch-id, p. ej. `dda92e817af1` → `1ffcbeb2b979` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/nemo-fix-flash.bundle` | 18.37 MiB | `66be1aaefa5e` | KEEP | 35 fuera de main y READY. gemma4: production prefill uses the admitted flash selector; lookup multi composes with the arbiter; ALLON booleans normalised `66be1aaefa5e`. 1 por patch-id, p. ej. `dda92e817af1` → `1ffcbeb2b979` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-dense-a8-bw.bundle` | 659.09 KiB | `128c41b692a2` | KEEP | 91 fuera de main y READY. Qwen shared Q8 rows A8 GEMV: opt-in STRIX_Q8_ROWS_BW=1 (depth-4 prefetch, 4-wave workgroups, R=1), same dot/reduction order `128c41b692a2`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-fix-262.bundle` | 18.70 MiB | `0e1fd8a9ff62` | KEEP | 87 fuera de main y READY. Qwen ALLON long-prompt gate: apply it to the real process environment right after CLI parsing, before eager exec, preflight, model load and config resolution (round 2; first version came too late) `0e1fd8a9ff62`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-fix-rev.bundle` | 18.75 MiB | `6a0e9ad39f9c` | KEEP | 86 fuera de main y READY. Qwen: route-I8 producer/consumer format and MoE tiers vs direct-B composition fixes (see REPORT.md, Sol fix run on rev-qwen.md BUGs) `6a0e9ad39f9c`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-fix-w12.bundle` | 7.36 KiB | `49a36ac902f6` | KEEP | 89 fuera de main y READY. Qwen QSA W12: mark two helpers maybe_unused for the strict test TU `49a36ac902f6`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-iq2xs-fast.bundle` | 9.65 KiB | `a7586b431e79` | KEEP | 17 fuera de main y READY. Qwen IQ2 mixed packs: opt-in per-role FAST routing (STRIX_QWEN_IQ_MIXED_ROUTE=1) `a7586b431e79` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-pipepf-pp2c.bundle` | 697.22 KiB | `3ec544194661` | KEEP | 94 fuera de main y READY. qwen PP2c: unset chunk = measured-fastest 4096 rows (exact; 32K 12.1-12.4 s vs legacy 15.3, 128K 47.2 vs 47.8); auto stays opt-in; strict fix in pair tests (range-loop copy) `3ec544194661`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-pipepf-pp3.bundle` | 772.04 KiB | `b357060480eb` | KEEP | 102 fuera de main y READY. qwen PP2: the prefill-only tail refusal names STRIX_QWEN_PF_PIPE_DECODE=1 for arbitrary prompt lengths `b357060480eb`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-pipepf1.bundle` | 11.79 KiB | `8c5427b4fa76` | KEEP | 88 fuera de main y READY. Qwen prefill PP1: opt-in layer range + seam save/load + split-test mode `8c5427b4fa76`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-pipepf2.bundle` | 25.64 KiB | `6435a599313d` | KEEP | 89 fuera de main y READY. Qwen prefill PP2: opt-in two-node pipelined prefill over USB4 `6435a599313d`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-win16.bundle` | 17.51 KiB | `e7b7b69602e8` | KEEP | 90 fuera de main y READY. Qwen cohort: automatic per-cycle policy (STRIX_COHORT_AUTO, default on) `e7b7b69602e8`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/xport-usb4-u1.bundle` | 11.38 KiB | `755290bc04ce` | KEEP | 5 fuera de main y READY. dist: opt-in per-exchange accounting (STRIX_DIST_XCH_STATS=1) `755290bc04ce` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/xport-usb4-u1b.bundle` | 114.76 KiB | `7423cec53c6c` | KEEP | 17 fuera de main y READY. dist: STRIX_DIST_XCH_STATS=2 per tag-kind / layer-band wait and compute-gap breakdown `7423cec53c6c` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/merge/agyA-wsl.bundle` | 5.22 KiB | `d8859a72696c` | KEEP | 1 fuera de main y READY. Record shared transport startup controls through envcfg `ccefbd385bc5`. 5 por patch-id, p. ej. `d8859a72696c` → `257197f12af3` | `wave4/mergeagyA-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/agyB-wsl.bundle` | 17.21 KiB | `678fcebf7597` | KEEP | 4 fuera de main y READY. bench: share an opt-in per-node lease between build and GPU turns `7351f8e44d92`. 4 por patch-id, p. ej. `678fcebf7597` → `d94c16530222` | `wave4/mergeagyB-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/agyC.bundle` | 6.05 KiB | `9d408592e8d1` | KEEP | 1 fuera de main y READY. Share slot-to-rank draft ownership `9d408592e8d1`. 3 por patch-id, p. ej. `043fae465aac` → `1128e7905017` | `wave4/mergeagyC-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/agyD-ef6-wsl.bundle` | 5.00 KiB | `681f8c157acf` | KEEP | 3 fuera de main y READY. Allow budgeted warm-up samples in shared arm selection `681f8c157acf` | `wave4/mergeagyD-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/agym-wsl.bundle` | 93.68 KiB | `8ab322eaa599` | KEEP | 1 fuera de main y READY. minimax: add opt-in packed prefill and slot-owned cohort drafting `8ab322eaa599`. 4 por patch-id, p. ej. `18c0c247825e` → `989fc98ecc09` | `wave4/merge/agym-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ci1354.bundle` | 1.25 KiB | `48aec4b06c66` | KEEP | 123 fuera de main y READY. attn_core attend: the packed narrow-cache read keeps one dot and one update per kernel `4936ea051b54`. 1 por patch-id, p. ej. `f134ff068ec3` → `da0120b05051`. 1 por árbol Git idéntico | `wave4/merge/ci1354-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/dcx_graph.bundle` | 13.37 KiB | `ab84a47d60e4` | KEEP | 1 fuera de main y READY. Bind resident Inkling HIP decode and verify to shared graph replay `ab84a47d60e4`. 1 por patch-id, p. ej. `9debb4e40828` → `fa62d7900a12` | `wave4/merge/dcx_graph-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/docs13.bundle` | 9.49 KiB | `e150a7822bdd` | KEEP | 123 fuera de main y READY. attn_core attend: the packed narrow-cache read keeps one dot and one update per kernel `4936ea051b54`. 2 por patch-id, p. ej. `e150a7822bdd` → `72891368fbb5` | `wave4/merge/docs13-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/g_o254.bundle` | 11.41 KiB | `96c6deac4106` | KEEP | 2 fuera de main y READY. Add a scoped production override for Trellis WMMA tiles `96c6deac4106` | `wave4/merge/g_o254-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ink_dspark.bundle` | 1.84 KiB | `b7633f55f704` | KEEP | 1 fuera de main y READY. inkling2: keep HIP lane speculation to one live request by default `b7633f55f704` | `wave4/merge/ink_dspark-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ink_srv.bundle` | 6.75 KiB | `7001fe9e6748` | KEEP | 1 fuera de main y READY. Share request-sized Inkling HIP prefill between serve and CLI `7001fe9e6748` | `wave4/merge-ink_srv-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/la-guard-replay-warn.bundle` | 139.75 KiB | `082e7eedcbbf` | KEEP | 3 fuera de main y READY. gpu_guard: a hung later replay query is killed, retried once and recorded as a warning `98c09c1ece82` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/merge/la-verify-window-rows.bundle` | 145.51 KiB | `ffb65285bd3e` | KEEP | 5 fuera de main y READY. tests: shared linear cache bounds case compiles (float images, escaped newlines) `ffb65285bd3e` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/merge/lb_ink-wsl.bundle` | 22.86 KiB | `34eb7e1b232f` | KEEP | 2 fuera de main y READY. inkling2: opt into integer dense and expert projections by phase `0a43e5b6f3b6`. READY `bf3f482f5e6c3611209afe8efed72976ffd45feb`, `388abea4df013ae56af25291d1f09cc6aced6dd6` (coord [48574](../../ds41-coord.md#L48574)) | `wave4/merge/lb_ink-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/lb_moe-wsl.bundle` | 16.12 KiB | `95faf74bee8e` | KEEP | 1 fuera de main y READY. models: expose opt-in HIP low-bit expert prefill pilots `95faf74bee8e`. READY `5c3c7c2f705978340e33cda9701c22456cef4353` (coord [48574](../../ds41-coord.md#L48574)) | `wave4/merge/lb_moe-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/lb_qwen.bundle` | 16.97 KiB | `ce22327c89ab` | KEEP | 1 fuera de main y READY. Bind Qwen prefill to allocated low-bit projections and experts `0bd962cbe632`. READY `6901600b8156afa04b589e0eaaf400509355d321`, `91656a742dda11dd38fc66bb4f3dfe29b9fbdd97` (coord [48574](../../ds41-coord.md#L48574)) | `wave4/merge/lb_qwen-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/review13.bundle` | 4.85 KiB | `499b9efe1b36` | KEEP | 1 fuera de main y READY. Fix integration route agreement and shared transport regressions `499b9efe1b36` | `wave4/merge/review13-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_lanekv.bundle` | 13.78 KiB | `4cd0eb45468e` | KEEP | 1 fuera de main y READY. Share prepared BF16 key tiles across decode rows `781cbbfbe876`. READY `4cd0eb45468e23cd7bee262c001c1233cdc7e3f8` (coord [48462](../../ds41-coord.md#L48462)) | `wave4/merge/rg_lanekv-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_w4a4moe-wsl.bundle` | 10.97 KiB | `5ecb961029ea` | KEEP | 1 fuera de main y READY. Gate grouped MoE prefill operand selection by sealed bands `d2a73d972e54`. READY `5ecb961029eaf142cde947db0abf775fd9289c32` (coord [48458](../../ds41-coord.md#L48458)) | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/merge/rmtri6.bundle` | 62.78 KiB | `3c61db793007` | KEEP | 3 fuera de main y READY. Expose forced CUDA Inkling verify rows and logits through the native CLI `47ec1f2b6b2e`. 8 por patch-id, p. ej. `3c61db793007` → `6066112e7770` | `wave4/merge/rmtri6-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/spec_layout.bundle` | 621.33 KiB | `e99f967da745` | KEEP | 8 fuera de main y READY. test(spec): follow canonical drafter sources in host audits `ee3531f9ec0b`. 6 por patch-id, p. ej. `e99f967da745` → `d8135569b065` | `wave4/merge-spec_layout-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/dedup2/dedup2.bundle` | 47.95 KiB | `39d35e27f02c` | KEEP | 48 fuera de main y READY. docs(inkling2): record kernel bindings and device identity gates `39d35e27f02c` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/next1112/inkling_lead2-brief-task.txt`, `wave4/next1112/inkling_lead2-brief.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/fastbind/fastbind.bundle` | 20.89 KiB | `420565bdbfa9` | KEEP | 61 fuera de main y READY. Bind Inkling Mini FAST qualification to resident Q8_0 `420565bdbfa9` | `wave4/next1112/ink_fast_lead-brief-task.txt`, `wave4/next1112/ink_fast_lead-brief.txt` |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/fastq/fastq.bundle` | 12.68 KiB | `bb71e7559b37` | KEEP | 45 fuera de main y READY. feat(weight): plan Inkling Q8_0 matrices at load `bb71e7559b37` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/fastq2/fastq2.bundle` | 15.40 KiB | `2d260acb75e5` | KEEP | 46 fuera de main y READY. Prepare Inkling compact Q8_0 residency and native qualification `2d260acb75e5` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/spec/spec.bundle` | 13.67 KiB | `1691340d7f87` | KEEP | 45 fuera de main y READY. feat(inkling2): bind CPU verification to shared block speculation `1691340d7f87` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/spec2/spec2.bundle` | 15.91 KiB | `e5046b9f418e` | KEEP | 46 fuera de main y READY. Stage Inkling resident verification through shared sessions `e5046b9f418e` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/specbind/specbind.bundle` | 29.31 KiB | `f35a1f4e6b63` | KEEP | 61 fuera de main y READY. Bind Inkling resident speculation to shared lookup and verification `f35a1f4e6b63` | `wave4/next1112/ink_fast_lead-brief-task.txt`, `wave4/next1112/ink_fast_lead-brief.txt` |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead2-recovered/serve.bundle` | 26.97 KiB | `40a9f21da7d6` | KEEP | 33 fuera de main y READY. Serve Inkling 2 Mini through shared decode cohorts `40a9f21da7d6` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/next1112/int/int_hip-kit/int_hip.bundle` | 5.08 MiB | `04ff7c1b5eb8`, `12f663a07857`, `359179b2c016` (+4) | KEEP | 50 fuera de main y READY. Merge commit 'dac572034' into int/qhengine `359179b2c016`. 2 por patch-id, p. ej. `f0a091b52bcb` → `60afbc87bd48` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/next1112/mrg_old/deleted-branches-1119.bundle` | 26.45 MiB | — | KEEP | Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional-locks', '--git-dir=/tmp/wt_inventory-data/repo.git', 'bundle', 'list- | `wave4/handoff/main-1119.md`, `wave4/next1112/WAVE3-STATUS55.md` |
| `D:/tmp/cluster-opus-spec/wave4/next1112/mrg_old/deleted-branches-1119b.bundle` | 6.40 MiB | — | KEEP | Command '['git', '-c', 'safe.directory=*', '-c', 'gc.auto=0', '-c', 'core.fsmonitor=false', '--no-replace-objects', '--no-optional-locks', '--git-dir=/tmp/wt_inventory-data/repo.git', 'bundle', 'list- | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/next1112/scl_dev-node/scl.bundle` | 36.92 MiB | `07b32cd99171` | KEEP | 126 fuera de main y READY. spec: scored verify windows (row scores, keep-0 discard) and the SCL decode controller; Inkling 2 Mini binds SCL on the command line, server resolves --scl `07b32cd99171`. 2 por patch-id, p. ej. `9581d32b984c` → `6a217c0551b7` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/next1112/scl_dev-node/scl2.bundle` | 1.05 KiB | `1f58877f5c9d` | KEEP | 127 fuera de main y READY. quality: SCL contrast compares raw logits over the plausible set (the log-normalisers do not move the argmax) `1f58877f5c9d`. 2 por patch-id, p. ej. `9581d32b984c` → `6a217c0551b7` | Sin mención localizada |
| `D:/tmp/cluster-opus-spec/wave4/qwenprefill-rc/decode-stall.bundle` | 3.35 KiB | `d1bffcc949c2` | KEEP | 16 fuera de main y READY. Fix mlock warning literal `d1bffcc949c2` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/qwenprefill-rc/report.md`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/qwenprefill-rc/prefill-rc.bundle` | 5.73 KiB | `50b10eb2db06` | KEEP | 17 fuera de main y READY. Swizzle key row % 8 (128-bit LDS pass = 8 rows); per-lane XOR key in the fragment loops `50b10eb2db06` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/qwenprefill-rc/report.md`, `wave4/qwenprefill-redo/brief.md` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/qwenprefill-redo/prefill-redo.bundle` | 18.92 KiB | `1b6355415f9f` | KEEP | 21 fuera de main y READY. MoE bit 6: exponent-field Q5_1 check, K-quant check once per superblock; adaptive batch-major (128-assignment batches at >= 96 per expert); docs for the redone selectors `1b6355415f9f` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/qwenprefill-redo/report.md`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/qwenprefill/mall-ready.bundle` | 3.93 KiB | `38b475c11967` | KEEP | 5 fuera de main y READY. Qualify the shared down cache pilot on production Qwen and narrow R8 `38b475c11967` | `wave4/qwenprefill/report.md` |
| `D:/tmp/cluster-opus-spec/wave4/qwenprefill/prefill-ready.bundle` | 10.41 KiB | `4588174510a4` | KEEP | 6 fuera de main y READY. Record production-base native model equality for prefill schedules `4588174510a4` | `wave4/qwenprefill/report.md` |
| `D:/tmp/cluster-opus-spec/wave4/qwenprefill32k/prefill32k.bundle` | 8.41 KiB | `0c5e628c2f68` | KEEP | 71 fuera de main y READY. Dense rows: strided launches for the GDN input projection only (output stays at 256 rows, fixture p4) `0c5e628c2f68` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/qwenprefill32k/report.md`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/qwenyarn/qwen-yarn.bundle` | 624.63 KiB | `e2756ae4f299` | KEEP | 85 fuera de main y READY. Qwen prefill MoE: tier and tile64-remainder down kernels declare RouteI8=false and route_top_k for the shared down body `e2756ae4f299`. 2 por patch-id, p. ej. `593dc2fc36d0` → `0ffc213321aa` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/qwenyarn/report.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/r1fuse/r1fuse.bundle` | 7.38 KiB | `8bf3c3c0e400` | KEEP | 514 fuera de main y READY. Match route validation and fix the empty-ownership fixture `8bf3c3c0e400` | `wave4/r1fuse/delivery-manifest.json`, `wave4/r1fuse/report.md` |
| `D:/tmp/cluster-opus-spec/wave4/redo-k2moe/artifacts/k2moe-redo.bundle` | 14.86 KiB | `cc2bc70df680` | KEEP | Historia independiente de Strix. strix-trellis: independent EXL3/QTIP trellis inference library for AMD Strix Halo (gfx1151) 5acf0905a358 | `wave4/merge/br_x-scratch/coord.txt`, `wave4/next1112/ds41_k2-STATE.md`, `wave4/redo-k2moe/report.md` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/redo-qwenhc/qwen-hc-splitk.bundle` | 8.79 KiB | `602f0c71f5c5` | KEEP | 13 fuera de main y READY. Opt-in static split-K persistent HC mix (STRIX_HC_PERSISTENT_B) and UC-weight HC bench `602f0c71f5c5` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/redo-qwenhc/report.md`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/redo-serve/qwen-serve-fastprefill.bundle` | 3.92 KiB | `7c0300c49a1e` | KEEP | 16 fuera de main y READY. Batched tiled prompt: fix the tail unit's backend/owner pointers `7c0300c49a1e` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/redo-serve/report.md`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/redo-trellis/artifacts/engine-w4-trellis.bundle` | 16.22 KiB | `62048dc15d52` | KEEP | 526 fuera de main y READY. Turn the grouped o_a runner and the q_a and kv pair on by default and document the trellis attention production set `62048dc15d52` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/redo-trellis/report.md`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/redo-trellis/artifacts/strix-trellis-oa-group.bundle` | 21.19 KiB | `b4692cfad480` | KEEP | Historia independiente de Strix. strix-trellis: independent EXL3/QTIP trellis inference library for AMD Strix Halo (gfx1151) 5acf0905a358 | `wave4/merge/br_x-scratch/coord.txt`, `wave4/redo-trellis/report.md`, `wave4/sglidea/sol1-evidence/ds41-coord.snapshot.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/swarm/sw_drafter.bundle` | 7.68 KiB | `9a93ed95eb87` | KEEP | 54 fuera de main y READY. inkling2: bind CUDA block drafter geometry and keep greedy replies on device `9a93ed95eb87` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/dcx_review.bundle` | 8.32 MiB | `65c01740421b` | KEEP | 8 fuera de main y READY. Exercise Qwen graph pool planning for each KV format `65c01740421b`. 11 por patch-id, p. ej. `c0e47485ca76` → `d13d132ec277`. READY `d5890f9d34504ced0e510dd03b6f281fe742d1d8` (coord [48585](../../ds41-coord.md#L48585)) | `wave4/mergedcx_review-REPORT.md` |
| `D:/tmp/dev14-mixed_taps.bundle` | 12.71 KiB | `4da665b59c7c` | KEEP | 147 fuera de main y READY. Price mixed draft rows apart from plain cohort rounds `4da665b59c7c`. 14 por patch-id, p. ej. `4c5512db3a8a` → `28011201b332` | Sin mención localizada |
| `D:/tmp/dflt_audit.bundle` | 23.73 KiB | `90cd0941f330` | KEEP | 8 fuera de main y READY. Scope K8V4 to generation with speculation disabled `89b785007859`. READY `90cd0941f330ddb6021be5481eaa2ab699b6d0d5`, `2995761a3ba368de115c916a5b4653bc29c0b907`, `401c91e97b7b8a9c8b13205f921005b8e262d282`, `84f56224b7b2c4e56d2fbb92470ea7cf74cc71fe`, `afb2afe49a8adef222045ed8544835e8377b90ba`, `cba87c8f03f4d97c38895c449838f8b2d911410c` (coord [48409](../../ds41-coord.md#L48409), [48474](../../ds41-coord.md#L48474), [48588](../../ds41-coord.md#L48588), [48605](../../ds41-coord.md#L48605)) | `wave4/merge/dflt_audit-REPORT.md` |
| `D:/tmp/dx_fastdef.bundle` | 10.42 KiB | `88d945acbc04` | KEEP | 1 fuera de main y READY. Bind Inkling FAST SP4 to its governed pack in CLI and HTTP `88d945acbc04` | `wave4/merge/dx_fastdef-REPORT.md` |
| `D:/tmp/erniecore.bundle` | 10.45 KiB | `6630094a32d4` | KEEP | 1 fuera de main y READY. Bind ERNIE pair and serve to the shared profile resolver `6630094a32d4` | `wave4/merge/erniecore-REPORT.md` |
| `D:/tmp/glmpf.bundle` | 7.78 KiB | `de592c28f610` | KEEP | 1 fuera de main y READY. glm: group TP2 prefill MoE and cohort MTP catch-up `de592c28f610` | `wave4/mergeglmpf-REPORT.md` |
| `D:/tmp/ink_cuda4.bundle` | 17.64 KiB | `bf2eb85c18bd` | KEEP | 9 fuera de main y READY. Optimization catalog: verify window program and CUDA one-row latency forms (predictions; q49 pending) `bf2eb85c18bd` | `wave4/next1112/ink_cuda4-REPORT.md` |
| `D:/tmp/ink_turbo.bundle` | 6.75 KiB | `89a1dc0587b1` | KEEP | 1 fuera de main y READY. inkling2: --profile turbo applies the calibrated q4 decode row by default `89a1dc0587b1` | Sin mención localizada |
| `D:/tmp/ink_turbo2.bundle` | 15.00 KiB | `80bc9cec409b` | KEEP | 2 fuera de main y READY. inkling2: served --profile turbo forwards the engine's TURBO column `80bc9cec409b` | Sin mención localizada |
| `D:/tmp/ink_turbo3.bundle` | 16.09 KiB | `e50d453329f1` | KEEP | 3 fuera de main y READY. tests: a served TURBO preset may forward the TURBO column `e50d453329f1` | Sin mención localizada |
| `D:/tmp/ink_turbo4.bundle` | 14.15 KiB | `9f8a4ec456a4` | KEEP | 1 fuera de main y READY. inkling2: served --profile turbo forwards the TURBO column; the calibrated q4 row loads on the default served route `9f8a4ec456a4` | Sin mención localizada |
| `D:/tmp/int4fast.bundle` | 31.05 KiB | `90a8c85e31d5` | KEEP | 2 fuera de main y READY. Add a shared Int8G16 key and Int4G16 value shadow `90a8c85e31d5`. 2 por patch-id, p. ej. `59707ea720a2` → `8f80edd9e5ef` | `wave4/mergeint4fast-REPORT.md` |
| `D:/tmp/lb_dense.bundle` | 10.55 KiB | `62e635e6353f` | KEEP | 1 fuera de main y READY. Connect shared HIP low-bit prefill to Gemma 4 E4B `62e635e6353f`. READY `c3e05c0f745d130ac71ebfa55bde0f788daab83b` (coord [48574](../../ds41-coord.md#L48574)) | `wave4/mergelb_dense-REPORT.md` |
| `D:/tmp/nvfp4why.bundle` | 51.57 KiB | `a28b66a4e727` | KEEP | 2 fuera de main y READY. Respect decode row limit in the CUDA KV shadow fixture `a28b66a4e727`. 3 por patch-id, p. ej. `a5cd8f28e3de` → `e3399d7b8d3c` | `wave4/merge/nvfp4why-REPORT.md` |
| `D:/tmp/prime.bundle` | 8.13 KiB | `da5b5cf9118e` | KEEP | 1 fuera de main y READY. Defer eligible drafter priming to decode `da5b5cf9118e` | `wave4/mergeprime-REPORT.md` |
| `D:/tmp/qpipe2.bundle` | 14.07 KiB | `91110b05645f` | KEEP | 1 fuera de main y READY. Bind ERNIE pair inspection to shared deployment budgets `91110b05645f`. 1 por patch-id, p. ej. `9fbb5f698a28` → `5ac26ceaba22` | `wave4/merge/qpipe2-REPORT.md`, `wave4/merge/qpipe3-task.md` |
| `D:/tmp/qpipe3.bundle` | 27.95 KiB | `4a1f0330475e` | KEEP | 1 fuera de main y READY. Bind ERNIE pair inspection to shared deployment budgets `91110b05645f`. 2 por patch-id, p. ej. `4a1f0330475e` → `d773fb30bac0` | `wave4/merge/qpipe3-REPORT.md`, `wave4/next1112/integ17d-brief.txt` y coord |
| `D:/tmp/rg_dflash2dev.bundle` | 10.76 KiB | `c3fc48d8270d` | KEEP | 1 fuera de main y READY. spec: align resident DFlash row operations with the host oracle `f601179f0c39`. READY `c3fc48d8270dad5ab5b4e4c2a6d69794a578794a` (coord [48394](../../ds41-coord.md#L48394)) | `wave4/merge/rg_dflash2dev-REPORT.md` y coord |
| `D:/tmp/rg_w6draft.bundle` | 20.39 KiB | `bb5a3009046a` | KEEP | 1 fuera de main y READY. core: add Q6P32 WMMA projections for speculative drafters `ae973a06e1fc`. READY `bb5a3009046aa294fe543865a46e41044730a429`, `64eac6943bf55f119bdad02d82bc0b3e2fd7ba33` (coord [48394](../../ds41-coord.md#L48394), [48605](../../ds41-coord.md#L48605)) | `wave4/merge/rg_w6draft-REPORT.md` y coord |
| `D:/tmp/stackB.bundle` | 615.90 KiB | `751bd23d974a` | KEEP | 5 fuera de main y READY. Keep moved drafter fixtures and source audits bound to canonical paths `64af195a1fa0`. 10 por patch-id, p. ej. `751bd23d974a` → `9e0b4bfce81e` | `wave4/mergestackB-REPORT.md` |
| `D:/tmp/wslfails.bundle` | 34.95 KiB | `b22d8a6ddc5b` | KEEP | 3 fuera de main y READY. Drive the cohort draft premium fixture with its fake clock `95fb2ff492ea`. 6 por patch-id, p. ej. `b22d8a6ddc5b` → `e7282c9e3b8c` | `wave4/merge/wslfails-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_draftrunner.bundle` | 9.98 KiB | `16e5764b05d1` | KEEP-UNTIL-MERGE | READY `16e5764b05d1320ff017d5e5c095b8f385433a03`, `b1e9d5fa2d0ff71d6a5f635cce0272c737f93556` (coord [48464](../../ds41-coord.md#L48464), [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605)) | `wave4/merge/rg_draftrunner-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_flashmtp.bundle` | 10.02 KiB | `58d2d01f8f21` | KEEP-UNTIL-MERGE | READY `58d2d01f8f213db4f66836b8c226768460e56ec7` (coord [48395](../../ds41-coord.md#L48395), [48409](../../ds41-coord.md#L48409)) | `wave4/merge/rg_flashmtp-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_inkconv.bundle` | 8.90 KiB | `56e6866fef67` | KEEP-UNTIL-MERGE | READY `56e6866fef67246fc8c67834c559dc080b056f6a`, `a79926886bf6f3e8b5647d26a5eaac055cddd2e9` (coord [48426](../../ds41-coord.md#L48426), [48605](../../ds41-coord.md#L48605)) | `wave4/merge/rg_inkconv-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_lanespec.bundle` | 14.27 KiB | `1731a88ece1e` | KEEP-UNTIL-MERGE | READY `1731a88ece1e6f6ee90f1131ee70246a16aff14e`, `6ee757a6fe4148e122ee5398affe817a9d494421`, `b8e3703c7a73d74c5fb77288d321bec95f4a3e1f` (coord [48467](../../ds41-coord.md#L48467)) | `wave4/merge/rg_lanespec-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_liveness27.bundle` | 163.65 KiB | `2995761a3ba3` | KEEP-UNTIL-MERGE | READY `2995761a3ba368de115c916a5b4653bc29c0b907` (coord [48409](../../ds41-coord.md#L48409)) | `wave4/merge/rg_liveness27-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_pdl/rg_pdl.bundle` | 26.58 KiB | `9f7ad23c3283` | KEEP-UNTIL-MERGE | READY `9f7ad23c328303e4dea1aa11d3e73882ed8c3d95` (coord [48465](../../ds41-coord.md#L48465), [48638](../../ds41-coord.md#L48638)) | coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_sp3.bundle` | 32.42 KiB | `d5391a0ceb3e` | KEEP-UNTIL-MERGE | READY `d5391a0ceb3e84aca4372b836d8950a34e8a8c27`, `c573176a7d2a346575ec96fa138bc0699bb683c2` (coord [48457](../../ds41-coord.md#L48457), [48605](../../ds41-coord.md#L48605)) | `wave4/merge/rg_sp3-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_weightdata.bundle` | 10.84 KiB | `ba63df948389` | KEEP-UNTIL-MERGE | READY `ba63df9483891e62402d27bc1b26392799cdcfc7` (coord [48420](../../ds41-coord.md#L48420)) | `wave4/merge/rg_weightdata-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_widthgraph.bundle` | 401.61 KiB | `b4457f45ae14` | KEEP-UNTIL-MERGE | READY `b4457f45ae14886384472e0316e24e00ba985089`, `f5ed56b35b74311c094f8a371f993fc8e54f9e34` (coord [48418](../../ds41-coord.md#L48418), [48605](../../ds41-coord.md#L48605)) | `wave4/merge/rg_widthgraph-REPORT.md` |
| `D:/tmp/fx_cuda-f16.bundle` | 827 B | `f7036890e781` | KEEP-UNTIL-MERGE | READY `f7036890e781a5c5b491d3b578a6ed536ceb8b16` (coord [48567](../../ds41-coord.md#L48567)) | `wave4/merge/fx_cuda-REPORT.md` y coord |
| `D:/tmp/fx_cuda-inkling.bundle` | 801 B | `b8ead6696c62` | KEEP-UNTIL-MERGE | READY `b8ead6696c6250b103d4e46acec60bd2a8aeef7f`, `042f27ebb3405d65f399762e831109e0ee5a1688`, `0598c4fb2be1f5feaa28b30f8ff6498885ec73f7`, `0819e6e18645c312facd17023da02f6c0e1dd0ec`, `0886ae8de9fb1b8e820423ec38dda88187fb2a16`, `08ef1938a20681d79457b1d281f82f39467926fb`, `0cb28a544be539bd5946900fb776e6faea3d5907`, `0d1753d4615d7cf21ec074b0bcfe6ae3053cbbfb` y 80 más en el índice (coord [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605), [48622](../../ds41-coord.md#L48622)) | `wave4/next1112/integ19c-brief.txt`, `wave4/next1112/integ19d-brief.txt` y coord |
| `D:/tmp/fx_docs.bundle` | 5.32 KiB | `5849ec6c8496` | KEEP-UNTIL-MERGE | READY `5849ec6c84966f2fc78d8936b3fcaa856aeb3b39`, `042f27ebb3405d65f399762e831109e0ee5a1688`, `0598c4fb2be1f5feaa28b30f8ff6498885ec73f7`, `0819e6e18645c312facd17023da02f6c0e1dd0ec`, `0886ae8de9fb1b8e820423ec38dda88187fb2a16`, `08ef1938a20681d79457b1d281f82f39467926fb`, `0d1753d4615d7cf21ec074b0bcfe6ae3053cbbfb`, `0f425a0991cab1b12799ec2a39fad28076684e21` y 79 más en el índice (coord [48578](../../ds41-coord.md#L48578), [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605), [48622](../../ds41-coord.md#L48622)) | `wave4/merge/fx_docs-REPORT.md`, `wave4/next1112/integ19c-brief.txt`, `wave4/next1112/integ19d-brief.txt` y coord |
| `D:/tmp/fx_folds-hostfix.bundle` | 1.25 KiB | `0cb28a544be5` | KEEP-UNTIL-MERGE | READY `0cb28a544be539bd5946900fb776e6faea3d5907`, `042f27ebb3405d65f399762e831109e0ee5a1688`, `0598c4fb2be1f5feaa28b30f8ff6498885ec73f7`, `0819e6e18645c312facd17023da02f6c0e1dd0ec`, `0886ae8de9fb1b8e820423ec38dda88187fb2a16`, `08ef1938a20681d79457b1d281f82f39467926fb`, `0d1753d4615d7cf21ec074b0bcfe6ae3053cbbfb`, `0f425a0991cab1b12799ec2a39fad28076684e21` y 79 más en el índice (coord [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605)) | `wave4/next1112/integ19c-brief.txt`, `wave4/next1112/integ19d-brief.txt` y coord |
| `D:/tmp/fx_folds-partial.bundle` | 938.43 KiB | `dd9ff7112599` | KEEP-UNTIL-MERGE | READY `dd9ff7112599a97db839482ae8367f56f0f508cb`, `042f27ebb3405d65f399762e831109e0ee5a1688`, `0598c4fb2be1f5feaa28b30f8ff6498885ec73f7`, `0819e6e18645c312facd17023da02f6c0e1dd0ec`, `0886ae8de9fb1b8e820423ec38dda88187fb2a16`, `08ef1938a20681d79457b1d281f82f39467926fb`, `0d1753d4615d7cf21ec074b0bcfe6ae3053cbbfb`, `0f425a0991cab1b12799ec2a39fad28076684e21` y 78 más en el índice (coord [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605)) | `wave4/merge/fx_docs-REPORT.md` y coord |
| `D:/tmp/fx_pfint.bundle` | 87.89 KiB | `ad538b894c64` | KEEP-UNTIL-MERGE | READY `ad538b894c6414ef13778989cfb503045c62bc08`, `20b6202613b54a18d7e7996a9ae4ffc639294d49`, `2533ab2fce734896c43af0360447e00461a2c432`, `388abea4df013ae56af25291d1f09cc6aced6dd6`, `5c3c7c2f705978340e33cda9701c22456cef4353`, `64c30071f1fce32c1b08ea19950a2235cede0e27`, `67ec657af56c5fe6289474eecc3f2fdd7830fa50`, `6901600b8156afa04b589e0eaaf400509355d321` y 13 más en el índice (coord [48574](../../ds41-coord.md#L48574)) | `wave4/merge/fx_pfint-REPORT.md` |
| `D:/tmp/readme_cur.bundle` | 49.26 KiB | `4311580fac72` | KEEP-UNTIL-MERGE | READY `4311580fac7278717599f7d583c102eb27efa509` (coord [48445](../../ds41-coord.md#L48445)) | `wave4/merge/readme_cur-REPORT.md` y coord |
| `D:/tmp/rg_r1union-fix.bundle` | 17.14 KiB | `aec09b81e390` | KEEP-UNTIL-MERGE | READY `aec09b81e390a42c6a3a275a4fcd93ea8ac8e537`, `1a8ed7958b0cf48b950b2a2ac107eaeab7992bed`, `21685dbebea845ee507e75829f7e07e537a3f243` (coord [48461](../../ds41-coord.md#L48461), [48490](../../ds41-coord.md#L48490), [48500](../../ds41-coord.md#L48500)) | `wave4/merge/rg_r1union-REPORT.md` y coord |
| `D:/tmp/rg_r1union.bundle` | 13.37 KiB | `21685dbebea8` | KEEP-UNTIL-MERGE | READY `21685dbebea845ee507e75829f7e07e537a3f243`, `1a8ed7958b0cf48b950b2a2ac107eaeab7992bed` (coord [48461](../../ds41-coord.md#L48461), [48500](../../ds41-coord.md#L48500)) | coord |

## Directorios de build sin referencia localizada en wave4

Las rutas quedan para revisión. Un build puede contener recibos, código o cachés de un trabajo activo.

| Ruta | Tamaño | Indicador | Coordinación |
| --- | ---: | --- | --- |
| `D:/tmp/brt-port-ctl-build` | 361.84 MiB | `build.ninja` | Sin mención |
| `D:/tmp/brt-port-g4-build` | 448.34 MiB | `build.ninja` | Sin mención |
| `D:/tmp/brt2-eph-build` | 110.59 MiB | `build.ninja` | Sin mención |
| `D:/tmp/brt2-g13-build` | 10.74 MiB | `build.ninja` | Sin mención |
| `D:/tmp/brt2-g17-build` | 9.96 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-dev14-kv4cuda` | 128.71 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-dev14-nvfp4why` | 200.75 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-glm_rtx2-base/tierstream-cpu` | 96.38 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-glm_rtx2-base/tierstream-cuda` | 108.50 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-glm_rtx2-route/tierstream-cpu` | 96.38 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-glm_rtx2-route/tierstream-cuda` | 108.50 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-glm_rtx2/tierstream-cpu` | 96.38 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-glm_rtx2/tierstream-cuda` | 108.50 MiB | `build.ninja` | Sin mención |
| `D:/tmp/build-replyend2` | 341.98 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/.mm-shared-host` | 314.00 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/.mm-shared-msbuild` | 118.84 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/q1-bounded-model-copy-cpu-r1/build` | 36.31 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/q1-bounded-model-copy-cpu-r2/build` | 36.33 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/ctx1m-mem/build-cpu-names` | 1.78 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/diskfree/kept/scratch-gorgon-cluster2/scratch-gorgon/build/q6pauto-02b6e1b6/build` | 128.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/kvpool/review-defaulton3-probes/build` | 30.73 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/kvpool/review-defaulton3-probes/minibuild` | 5.59 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/kvpool/review-defaulton4-probes/build` | 12.25 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/kvpool/review-defaulton5-probes/build` | 10.82 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/lacache/build-cfg/installed-consumer/build` | 652.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/lacache/build-cfg/installed-consumer/build-legacy` | 664.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/.gap-res-api` | 7.59 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/.gap-res-api-target` | 342.52 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/.gap-res-host` | 67.76 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/.gap-res-ink` | 43.84 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/ci1354-engine-profile-host` | 54.64 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/ci1354-host` | 169.14 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/docs13-build` | 136.97 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/docs13-profile-build` | 12.52 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_cuda-build/cuda` | 6.34 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_glm-build/rtx/tierstream-cpu` | 96.38 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_glm-build/rtx/tierstream-cuda` | 108.50 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev4-winbuild` | 356.57 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_g-scale-build` | 113.88 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_i-hcspec-build` | 516.00 KiB | `nombre (revisar)` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_g-wslone/dense-a8-target-host-test` | 144.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_h-mm/b-tip` | 1.05 GiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_i-wsl/dense-a8-target-host-test` | 144.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/gap_ctl-build` | 17.64 MiB | `nombre (revisar)` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/held-host` | 272.29 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ13-wsl/dense-a8-target-host-test` | 144.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ14-wsl/dense-a8-target-host-test` | 144.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/mod_cglm-build/rtx/tierstream-cpu` | 96.38 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/mod_cglm-build/rtx/tierstream-cuda` | 108.50 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/perf_x-slots/build-perf-slots-host` | 349.78 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/perf_x-slots/build-perf-slots-owner` | 248.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/perf_x-sync/build/perf-host` | 221.36 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/tm-glm-build` | 4.73 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/mmdev/fix00ct/build-sol-host` | 32.20 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/653/bpc` | 5.44 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1113/dsexp-private/expert-host` | 572.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1113/wfmtcuda/frozen/p10-host-receipts/wfmt-host-builddir` | 16.81 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/predictor/impl/capture/build` | 1.49 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/sessioncache/minimax/cpu-build-fix` | 67.97 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/yarn/b3-base-hip` | 46.21 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/yarn/b3-build` | 384.00 KiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/yarn/b4-base-clean` | 35.14 MiB | `build.ninja` | Sin mención |
| `D:/tmp/cohort-q27o-cuda` | 154.97 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/ernie-tp-build` | 0 B | `nombre (revisar)` | Sin mención |
| `D:/tmp/lint16-base-build` | 6.26 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/rg-cuda-7067c20-bq` | 333.98 MiB | `CMakeCache.txt` | Sin mención |
| `D:/tmp/rg-cuda-7067c20-build` | 620.59 MiB | `CMakeCache.txt` | Mencionado |

## Bundles sin referencia localizada en wave4

| Ruta | Tamaño | Clase por contenido | Coordinación |
| --- | ---: | --- | --- |
| `D:/tmp/bx_ernie.bundle` | 55.15 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/ready-epilogue/ready-epilogue.bundle` | 10.52 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/amdprefill/base.bundle` | 7.34 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-full.bundle` | 13.25 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-top.bundle` | 7.33 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-top2.bundle` | 7.34 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-top3.bundle` | 75.24 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit-top4.bundle` | 87.16 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/benchkit/scratch/kit.bundle` | 60.74 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-rb1-74b00f0d4.bundle` | 15.98 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/glmpair/bundle/glmpair-rb2-7ff694a03.bundle` | 17.77 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/allon-glm-1109.bundle` | 62.99 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/allon-mm-1109.bundle` | 76.12 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-device-profile.bundle` | 264.51 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-graph-s1-glm.bundle` | 255.89 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-graph-s2-ds41.bundle` | 276.42 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-graph-s3-qwen.bundle` | 293.70 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-graph-s4-minimax.bundle` | 326.98 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/arch-ops-rmsnorm.bundle` | 325.65 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-borrowed-transport.bundle` | 5.59 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-dist-probe-deadline-variants.bundle` | 3.95 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-glm-trellis-dedup.bundle` | 3.60 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-minimax-load-index-route.bundle` | 5.69 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/au-xport-minimax-caps-metric.bundle` | 8.29 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-moe-r1sched.bundle` | 144.18 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-oa-fused.bundle` | 150.05 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-proj-eff.bundle` | 145.31 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-startup-ready.bundle` | 149.01 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/ds41-trellis-r1.bundle` | 151.55 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-dec-graph-defon.bundle` | 17.03 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-dec-graph2.bundle` | 354.49 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-dec-study.bundle` | 340.69 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-defon-bisect-72285e8c0.bundle` | 13.57 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-defon-bisect-9e0df23e2.bundle` | 13.63 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-decode.bundle` | 18.46 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-fnbf16.bundle` | 18.52 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-hcchunk.bundle` | 18.57 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-kdaoverlap.bundle` | 18.50 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-mlapipe2.bundle` | 18.46 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-mtpserve.bundle` | 18.51 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-pfmeas.bundle` | 18.47 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-xhost.bundle` | 18.56 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-fix-xport.bundle` | 18.55 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/glm-pf-ws-bound.bundle` | 258.30 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mm-dec-study.bundle` | 350.02 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mm-pf-msa-fast.bundle` | 32.68 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s3.bundle` | 198.79 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s4.bundle` | 259.54 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s4b.bundle` | 288.13 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-glm-kvshard-s4c.bundle` | 300.40 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core1.bundle` | 156.10 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core2.bundle` | 169.38 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core3.bundle` | 183.61 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core4.bundle` | 203.62 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core5.bundle` | 242.07 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-moe-core6.bundle` | 242.01 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-backend-glmxfer.bundle` | 16.79 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-backend-mmxfer.bundle` | 64.46 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-backend.bundle` | 9.13 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-argmax.bundle` | 71.32 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-batchhalf.bundle` | 107.46 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-batchraw.bundle` | 103.14 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-halfsum.bundle` | 78.53 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-pfhalf.bundle` | 98.52 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-pfraw.bundle` | 92.30 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-ds41-rawslots.bundle` | 86.86 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/mod-xport-mm-pfx.bundle` | 141.80 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/moecore-dec-issue.bundle` | 342.17 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-dense-a8-bw.bundle` | 659.09 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-fix-262.bundle` | 18.70 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-fix-w12.bundle` | 7.36 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-iq2xs-fast.bundle` | 9.65 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-pipepf-pp2c.bundle` | 697.22 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-pipepf-pp3.bundle` | 772.04 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-pipepf1.bundle` | 11.79 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-pipepf2.bundle` | 25.64 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/qwen-win16.bundle` | 17.51 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/xport-usb4-u1.bundle` | 11.38 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/leveraudit/fix/xport-usb4-u1b.bundle` | 114.76 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_i-main.bundle` | 122.85 KiB | DELETE-OK | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/la-guard-replay-warn.bundle` | 139.75 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/la-verify-window-rows.bundle` | 145.51 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_pdl/rg_pdl.bundle` | 26.58 KiB | KEEP-UNTIL-MERGE | Mencionado |
| `D:/tmp/cluster-opus-spec/wave4/merge/rg_w4a4moe-wsl.bundle` | 10.97 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/fs_readme/fs-readme-final.bundle` | 5.48 KiB | DELETE-OK | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/fastq/fastq.bundle` | 12.68 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/fastq2/fastq2.bundle` | 15.40 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/spec/spec.bundle` | 13.67 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/inkling_lead/spec2/spec2.bundle` | 15.91 KiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/int/int_hip-kit/int_hip.bundle` | 5.08 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/mrg_old/deleted-branches-1119b.bundle` | 6.40 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/scl_dev-node/scl.bundle` | 36.92 MiB | KEEP | Sin mención |
| `D:/tmp/cluster-opus-spec/wave4/next1112/scl_dev-node/scl2.bundle` | 1.05 KiB | KEEP | Sin mención |
| `D:/tmp/dev14-mixed_taps.bundle` | 12.71 KiB | KEEP | Sin mención |
| `D:/tmp/ih.bundle` | 2.59 KiB | DELETE-OK | Sin mención |
| `D:/tmp/ink_turbo.bundle` | 6.75 KiB | KEEP | Sin mención |
| `D:/tmp/ink_turbo2.bundle` | 15.00 KiB | KEEP | Sin mención |
| `D:/tmp/ink_turbo3.bundle` | 16.09 KiB | KEEP | Sin mención |
| `D:/tmp/ink_turbo4.bundle` | 14.15 KiB | KEEP | Sin mención |
| `D:/tmp/lint16.bundle` | 2.97 KiB | DELETE-OK | Sin mención |
| `D:/tmp/rg_r1union.bundle` | 13.37 KiB | KEEP-UNTIL-MERGE | Mencionado |

<details>
<summary>Builds con referencia localizada en wave4</summary>

| Ruta | Tamaño | Indicador | Referencias |
| --- | ---: | --- | --- |
| `D:/tmp/build-dx_moegemv` | 216.06 MiB | `CMakeCache.txt` | `wave4/mergedx_moegemv-REPORT.md` |
| `D:/tmp/build-glm_rtx2` | 313.82 MiB | `build.ninja` | `wave4/next1112/disk_c-REPORT.md`, `wave4/next1112/glm_rtx2-REPORT.md`, `wave4/next1112/glm_rtx2-kit/model_ticket.sh` y coord |
| `D:/tmp/build-glm_rtx2-base` | 320.82 MiB | `build.ninja` | `wave4/next1112/glm_rtx2-REPORT.md`, `wave4/next1112/glm_rtx2-kit/model_ticket.sh` |
| `D:/tmp/build-glm_rtx2-route` | 475.77 MiB | `build.ninja` | `wave4/next1112/glm_rtx2-REPORT.md`, `wave4/next1112/glm_rtx3-kit/ticket.sh` y coord |
| `D:/tmp/build-kv4-cuda` | 224.62 MiB | `build.ninja` | `wave4/next1112/kv4-cuda-REPORT.md`, `wave4/next1112/kv4-cuda-STATE.md` |
| `D:/tmp/build-kv4cuda` | 226.30 MiB | `build.ninja` | `wave4/merge-kv4cuda-REPORT.md` |
| `D:/tmp/build-rtxpf-glmnat4` | 0 B | `nombre (revisar)` | `wave4/handoff/DISK-INVENTORY-1124.md`, `wave4/handoff/PC-DISK-1125.md`, `wave4/next1112/disk_c-REPORT.md` (+1) |
| `D:/tmp/ciru-lanecap-wslb` | 1.21 GiB | `CMakeCache.txt` | `wave4/merge/cleanup-1129-pass3.md`, `wave4/next1112/ciru_beat-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/lm-resume-host-build` | 2.51 MiB | `CMakeCache.txt` | `wave4/handoff/DISK-INVENTORY-1124.md` |
| `D:/tmp/cluster-opus-spec/lm-resume-host-build-final` | 2.80 MiB | `CMakeCache.txt` | `wave4/handoff/DISK-INVENTORY-1124.md` |
| `D:/tmp/cluster-opus-spec/scratch-review_dense/nvfp4_tile` | 820.00 KiB | `CMakeCache.txt` | `wave4/audit-agy/recovered/2d3840b6/tasks/task-10.log`, `wave4/audit-agy/recovered/2d3840b6/tasks/task-9.log`, `wave4/audit1119/audv_qwen-VERIFY.md` (+70) y coord |
| `D:/tmp/cluster-opus-spec/scratch-review_dense/qwen35_host_guards` | 2.71 MiB | `CMakeCache.txt` | `wave4/audit-agy/recovered/2d3840b6/tasks/task-10.log`, `wave4/audit-agy/recovered/2d3840b6/tasks/task-9.log`, `wave4/audit1121/audit_lead-REPORT.md` (+101) y coord |
| `D:/tmp/cluster-opus-spec/scratch-review_dense/qwen35_host_guards/duplicates` | 464.00 KiB | `CMakeCache.txt` | `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/review-rubric.md`, `wave4/archscan/report.md` (+441) y coord |
| `D:/tmp/cluster-opus-spec/spec-v1-qsa-host-build` | 25.52 MiB | `CMakeCache.txt` | `wave4/handoff/DISK-INVENTORY-1124.md` |
| `D:/tmp/cluster-opus-spec/spec-v1-qsa-portable-build` | 30.92 MiB | `CMakeCache.txt` | `wave4/handoff/DISK-INVENTORY-1124.md` |
| `D:/tmp/cluster-opus-spec/spec-v1-shared-portable-build` | 30.91 MiB | `CMakeCache.txt` | `wave4/handoff/DISK-INVENTORY-1124.md` |
| `D:/tmp/cluster-opus-spec/trellis/research/exl3-src/repo/build/temp.win-amd64-cpython-312/Release` | 837.06 MiB | `build.ninja` | `wave4/agentsproj/hlagents-control/resource-scripts-task.md`, `wave4/agentsproj/report.md`, `wave4/allon/ds41-report.md` (+5318) y coord |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_1094-build` | 307.30 MiB | `CMakeCache.txt` | `wave4/codex/cx_1094-build/CMakeCache.txt`, `wave4/codex/cx_1094-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/codex/cx_1094-build/CMakeFiles/TargetDirectories.txt` (+2) |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_1094-cuda-build` | 14.05 MiB | `CMakeCache.txt` | `wave4/codex/cx_1094-cuda-build/CMakeCache.txt`, `wave4/codex/cx_1094-cuda-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/codex/cx_1094-cuda-build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_1094-harness-build` | 3.79 MiB | `CMakeCache.txt` | `wave4/codex/cx_1094-harness-build/CMakeCache.txt`, `wave4/codex/cx_1094-harness-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/codex/cx_1094-harness-build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_758docs-build` | 218.79 MiB | `CMakeCache.txt` | `wave4/codex/cx_758docs-build/CMakeCache.txt`, `wave4/codex/cx_758docs-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/codex/cx_758docs-build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_758group-build` | 193.29 MiB | `CMakeCache.txt` | `wave4/codex/cx_758group-build/CMakeCache.txt`, `wave4/codex/cx_758group-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/codex/cx_758group-build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_758guard-build` | 192.29 MiB | `CMakeCache.txt` | `wave4/codex/cx_758guard-build/CMakeCache.txt`, `wave4/codex/cx_758guard-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/codex/cx_758guard-build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_sampler2-build` | 215.59 MiB | `CMakeCache.txt` | `wave4/codex/cx_sampler2-build/CMakeCache.txt`, `wave4/codex/cx_sampler2-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/codex/cx_sampler2-build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_sampler2-harness-build` | 2.27 MiB | `CMakeCache.txt` | `wave4/codex/cx_sampler2-harness-build/CMakeCache.txt`, `wave4/codex/cx_sampler2-harness-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/codex/cx_sampler2-harness-build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/corearch/codex-k1-recipe-evidence/frozen-5fb/native-build` | 107.17 MiB | `build.ninja` | `wave4/kvpool/code-attach-fit-report.txt`, `wave4/kvpool/code-defaulton-phase2-report.md`, `wave4/kvpool/code-defaulton-phase3-report.md` (+10) y coord |
| `D:/tmp/cluster-opus-spec/wave4/corearch/codex-k1-recipe-evidence/public-57ae/native-build` | 107.17 MiB | `build.ninja` | `wave4/kvpool/code-attach-fit-report.txt`, `wave4/kvpool/code-defaulton-phase2-report.md`, `wave4/kvpool/code-defaulton-phase3-report.md` (+10) y coord |
| `D:/tmp/cluster-opus-spec/wave4/ctx1m-mem/build-base` | 33.52 MiB | `build.ninja` | `wave4/cinfo-qpf/res/p2-c1/p2/gates/f16-code1k/ref-reused.json`, `wave4/cinfo-qpf/res/p2-c1/p2/gates/f16-prose8k/ref-reused.json`, `wave4/cleanup-c1-builds.txt` (+18) y coord |
| `D:/tmp/cluster-opus-spec/wave4/deep1111/ds41f/E-host-build` | 32.41 MiB | `CMakeCache.txt` | `wave4/deep1111/ds41f/E-host-build/CMakeCache.txt`, `wave4/deep1111/ds41f/E-host-build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/deep1111/ds41f/E-host-build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/deep1111/ds41f/K-host/build` | 504.00 KiB | `CMakeCache.txt` | `wave4/deep1111/ds41f/K-host/build/CMakeCache.txt`, `wave4/deep1111/ds41f/K-host/build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/deep1111/ds41f/K-host/build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/deep1111/ds41f/S3-host-tests/build` | 1.10 MiB | `CMakeCache.txt` | `wave4/deep1111/ds41f/S3-host-tests/build/CMakeCache.txt`, `wave4/deep1111/ds41f/S3-host-tests/build/CMakeFiles/CMakeConfigureLog.yaml`, `wave4/deep1111/ds41f/S3-host-tests/build/CMakeFiles/TargetDirectories.txt` |
| `D:/tmp/cluster-opus-spec/wave4/deep1111/ds41f/S4-build` | 95.57 MiB | `CMakeCache.txt` | `wave4/deep1111/ds41f/REPORT.md`, `wave4/deep1111/ds41f/S4-build/CMakeCache.txt`, `wave4/deep1111/ds41f/S4-build/CMakeFiles/CMakeConfigureLog.yaml` (+2) |
| `D:/tmp/cluster-opus-spec/wave4/diskfree/kept/scratch-gorgon-cluster2/scratch-gorgon/build-ryzenadj` | 88.00 KiB | `CMakeCache.txt` | `wave4/merge/br_x-scratch/coord.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/kvpool/on3-evidence/build-on3` | 28.00 KiB | `CMakeCache.txt` | `wave4/kvpool/fix-defaulton2-report.md`, `wave4/kvpool/on3-evidence/on3-results.json`, `wave4/kvpool/p-fix-defaulton2.txt` |
| `D:/tmp/cluster-opus-spec/wave4/kvpool/on3-evidence/build-on3-ci` | 24.00 KiB | `CMakeCache.txt` | `wave4/kvpool/fix-defaulton2-report.md`, `wave4/kvpool/on3-evidence/ci-registered-on3.json`, `wave4/kvpool/on3-evidence/on3-ci.sh` (+2) |
| `D:/tmp/cluster-opus-spec/wave4/lacache/build-cfg` | 2.50 MiB | `CMakeCache.txt` | `wave4/lacache/build-cfg/CMakeCache.txt`, `wave4/lacache/build-cfg/install_manifest.txt`, `wave4/lacache/prompt-lib.md` |
| `D:/tmp/cluster-opus-spec/wave4/lacache/build-source` | 1.03 MiB | `CMakeCache.txt` | `wave4/corearch/codex-k1-recipe-evidence/public-47f/ticket.sh`, `wave4/corearch/codex-k1-recipe-evidence/public-57ae/ticket.sh`, `wave4/glmoom/memceil/sol-2.md` (+1) |
| `D:/tmp/cluster-opus-spec/wave4/lacache/build-source-legacy` | 1.04 MiB | `CMakeCache.txt` | `wave4/lacache/build-source-legacy/CMakeCache.txt` |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-a-dcu` | 4.96 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-a-http.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-a-dcu2` | 9.90 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-a-http-retry.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-a-host` | 381.55 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-a-block-tests.cmd`, `wave4/merge/arch_x-a-build.cmd`, `wave4/merge/arch_x-a-direct-tests.cmd` (+4) |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-a-qcu` | 4.96 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-a-http.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-a-qcu2` | 10.14 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-a-http-retry.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-b-host` | 359.02 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-b-head.cmd`, `wave4/merge/arch_x-b-host.cmd`, `wave4/merge/arch_x-b-stats.cmd` (+2) |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-c-host` | 295.32 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-c-fp8.cmd`, `wave4/merge/arch_x-c-graph.cmd`, `wave4/merge/arch_x-c-host.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-e-host` | 8.00 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-e-host/CMakeCache.txt`, `wave4/merge/arch_x-e-proof/proof.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-hip-offline-attempt` | 292.00 KiB | `CMakeCache.txt` | `wave4/merge/arch_x-hip-offline-attempt/CMakeCache.txt`, `wave4/merge/arch_x-integrated-check.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/arch_x-integrated-host` | 48.42 MiB | `CMakeCache.txt` | `wave4/merge/arch_x-integrated-check.cmd`, `wave4/merge/arch_x-integrated-host/CMakeCache.txt` |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix-host-build` | 0 B (parcial) | `nombre (revisar)` | `wave4/merge/aud_fix-host.cmd`, `wave4/merge/aud_fix-num-build.cmd`, `wave4/merge/cleanup-1127-inventory.md` (+1) |
| `D:/tmp/cluster-opus-spec/wave4/merge/aud_fix3-host-build` | 0 B (parcial) | `nombre (revisar)` | `wave4/merge/aud_fix3-base-check.cmd`, `wave4/merge/aud_fix3-host.cmd`, `wave4/merge/cleanup-1127-inventory.md` (+2) |
| `D:/tmp/cluster-opus-spec/wave4/merge/band_kit-local/.band-host/pair` | 71.42 MiB | `CMakeCache.txt` | `wave4/agentsproj/hlagents-control/resource-task.md`, `wave4/agentsproj/hlagents-control/turn-adapter-task.md`, `wave4/agentsproj/hlagents-control/turn-fix-resume-task.md` (+8206) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/band_kit-local/.band-host/root` | 786.80 MiB | `CMakeCache.txt` | `wave4/COMMON.md`, `wave4/agentsproj/hlagents-control/mvp-final-review-task.md`, `wave4/agentsproj/hlagents-control/mvp-fix-task.md` (+3126) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/ciru_x-build` | 276.87 MiB | `CMakeCache.txt` | `wave4/merge/ciru_x-host.cmd`, `wave4/merge/ciru_x-retest.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ciru_x-graph-build` | 7.63 MiB | `CMakeCache.txt` | `wave4/merge/ciru_x-host.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/covtests-host-build` | 43.71 MiB | `CMakeCache.txt` | `wave4/merge/covtests-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-cuda-gb10` | 9.75 MiB | `CMakeCache.txt` | `wave4/merge/dev_x-cuda-build.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-cuda-portable` | 126.60 MiB | `CMakeCache.txt` | `wave4/merge/dev_x-cuda-build.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-cuda-qwen-ada` | 42.77 MiB | `CMakeCache.txt` | `wave4/merge/dev_x-cuda-build.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-cuda-qwen-native` | 43.13 MiB | `CMakeCache.txt` | `wave4/merge/dev_x-cuda-build.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dev_x-cuda-tuned` | 14.61 MiB | `CMakeCache.txt` | `wave4/merge/dev_x-cuda-build.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_cuda-build` | 25.38 MiB | `CMakeCache.txt` | `wave4/merge/dr_cuda-task.md`, `wave4/next1112/dr_cuda-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_cuda-build/flash` | 6.89 MiB | `CMakeCache.txt` | `wave4/agentsproj/prompt.txt`, `wave4/agentsproj/report.md`, `wave4/allon/nemotron-report.md` (+2968) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_ernie-build` | 7.70 MiB | `CMakeCache.txt` | `wave4/merge/dr_ernie-task.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_glm-build` | 615.82 MiB | `CMakeCache.txt` | `wave4/merge/dr_glm-task.md`, `wave4/next1112/dr_glm-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_glm-build/rtx` | 291.47 MiB | `CMakeCache.txt` | `wave4/COMMON.md`, `wave4/STATUS.md`, `wave4/adaptive/data/solve-ds41-rtx-floor.json` (+7100) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_hy4-build` | 383.06 MiB | `CMakeCache.txt` | `wave4/merge/dr_hy4-task.md`, `wave4/next1112/dr_hy4-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/dr_minimax-build` | 24.12 MiB | `CMakeCache.txt` | `wave4/merge/dr_minimax-task.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_clean-build` | 323.16 MiB | `build.ninja` | `wave4/merge/ernie_clean-task.md`, `wave4/next1112/ernie_clean-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_dev4-oproj-winbuild` | 293.85 MiB | `build.ninja` | `wave4/next1112/ernie_dev4/oproj-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_e-host-build` | 342.25 MiB | `CMakeCache.txt` | `wave4/merge/ernie_e-build.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/ernie_i-moe-build` | 77.52 MiB | `CMakeCache.txt` | `wave4/merge/ernie_i-moe-check.cmd`, `wave4/merge/ernie_i-moe-parity.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-cuda/core` | 9.93 MiB | `build.ninja` | `wave4/allon/nemotron-report.md`, `wave4/archscan/report.md`, `wave4/astraaudit/report.md` (+4176) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-cuda/full` | 2.23 GiB | `build.ninja` | `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/design-task.md` (+3167) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_b-cuda/qwen` | 27.87 MiB | `build.ninja` | `wave4/STATUS.md`, `wave4/agentsproj/report.md`, `wave4/allon/ds41-report.md` (+4279) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_e-cuda/full` | 2.26 GiB | `build.ninja` | `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/design-task.md` (+3168) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_f-cuda/full` | 117.05 MiB | `build.ninja` | `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/design-task.md` (+3167) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_g-cuda/full` | 171.27 MiB | `build.ninja` | `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/design-task.md` (+3167) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_g-wslone` | 10.24 GiB | `CMakeCache.txt` | `wave4/next1112/fix_g-REPORT.md`, `wave4/next1112/fix_h-STATE.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_g-wslone/tests/qwen35_host_guards/duplicates` | 244.00 KiB | `CMakeCache.txt` | `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/archscan/report.md`, `wave4/astraaudit/report.md` (+149) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_h-mm/b-main` | 1.05 GiB | `CMakeCache.txt` | `wave4/next1112/BUILDDS1-MANIFEST.md`, `wave4/next1112/DISK-INVENTORY.md`, `wave4/next1112/clusterperf1-STATE.md` (+1) |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_h2-cuda/full` | 179.28 MiB | `build.ninja` | `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/design-task.md` (+3167) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_i-cuda/coreonly` | 6.42 MiB | `build.ninja` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/merge/fix_i-cuda/status-fix.txt`, `wave4/next1112/br_clean2/coord-1119-1120.txt` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_i-cuda/full` | 881.84 MiB | `build.ninja` | `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/design-task.md` (+3167) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_i-wsl` | 943.07 MiB | `CMakeCache.txt` | `wave4/next1112/fix_i-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_i-wsl-lp` | 59.97 MiB | `CMakeCache.txt` | `wave4/next1112/fix_i-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_i-wsl/tests/qwen35_host_guards/duplicates` | 244.00 KiB | `CMakeCache.txt` | `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/archscan/report.md`, `wave4/astraaudit/report.md` (+149) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/fix_i-wslmain` | 36.23 MiB | `CMakeCache.txt` | `wave4/next1112/fix_i-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/fuse3-host-build` | 226.89 MiB | `CMakeCache.txt` | `wave4/merge/fuse3-host.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/graph_x-native` | 198.26 MiB | `build.ninja` | `wave4/merge/graph_x-cuda.cmd`, `wave4/merge/graph_x-segments-retry.cmd`, `wave4/merge/graph_x-segments.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/hy4_tp-local/build-hy4-tp` | 344.26 MiB | `build.ninja` | `wave4/merge/hy4_tp-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ13-cuda/full` | 2.63 GiB | `build.ninja` | `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/design-task.md` (+3168) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ13-wsl` | 1.01 GiB | `CMakeCache.txt` | `wave4/merge/ctest20-REPORT.md`, `wave4/merge/integ13-wsl.sh`, `wave4/next1112/integ13-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ13-wsl/tests/qwen35_host_guards/duplicates` | 244.00 KiB | `CMakeCache.txt` | `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/archscan/report.md`, `wave4/astraaudit/report.md` (+149) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ14-cuda/full` | 2.82 GiB | `build.ninja` | `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/design-task.md` (+3169) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ14-wsl` | 973.37 MiB | `CMakeCache.txt` | `wave4/merge/integ14-wsl.sh`, `wave4/next1112/integ14-REPORT.md`, `wave4/next1112/integ14b-REPORT.md` y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/integ14-wsl/tests/qwen35_host_guards/duplicates` | 236.00 KiB | `CMakeCache.txt` | `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/archscan/report.md`, `wave4/astraaudit/report.md` (+149) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/md_fix-parity-glm-idle` | 96.08 MiB | `build.ninja` | `wave4/merge/md_fix-parity-glm-idle.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/mod_cds-build` | 440.62 MiB | `nombre (revisar)` | `wave4/merge/mod_cds-task.md`, `wave4/next1112/mod_cds-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/mod_cds-build/native` | 183.70 MiB | `build.ninja` | `wave4/agentsproj/hlagents-control/mvp-fix-task.md`, `wave4/agentsproj/hlagents-control/phase3-admission-review-resume-task.md`, `wave4/agentsproj/hlagents-control/turn-fix-resume-task.md` (+1987) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/mod_cglm-build` | 430.45 MiB | `nombre (revisar)` | `wave4/merge/mod_cglm-task.md`, `wave4/next1112/mod_cglm-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/merge/mod_cglm-build/rtx` | 314.49 MiB | `build.ninja` | `wave4/STATUS.md`, `wave4/adaptive/report.md`, `wave4/agentsproj/report.md` (+4729) y coord |
| `D:/tmp/cluster-opus-spec/wave4/merge/num_x-host` | 219.43 MiB | `build.ninja` | `wave4/merge/num_x-host.cmd`, `wave4/merge/num_x-negative.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/num_x-sampler-cmake` | 212.88 MiB | `build.ninja` | `wave4/merge/num_x-sampler-host.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/perf_x-alloc-host` | 290.71 MiB | `build.ninja` | `wave4/merge/perf_x-alloc-build.cmd` |
| `D:/tmp/cluster-opus-spec/wave4/merge/sp_quality-build` | 425.75 MiB | `CMakeCache.txt` | `wave4/merge/sp_quality-task.md`, `wave4/next1112/sp_quality-REPORT.md` |
| `D:/tmp/cluster-opus-spec/wave4/mmdev/kitcap/build-capture-host` | 2.78 MiB | `CMakeCache.txt` | `wave4/mmdev/kitcap/build-host/sol-kitcap-report.md`, `wave4/mmdev/sol-kitcap-report.md` |
| `D:/tmp/cluster-opus-spec/wave4/mmdev/kitcap/build-host` | 225.48 MiB | `CMakeCache.txt` | `wave4/handoff/DISK-INVENTORY-1124.md` |
| `D:/tmp/cluster-opus-spec/wave4/mmdev/kitv2-capture-build` | 2.51 MiB | `CMakeCache.txt` | `wave4/mmdev/sol-kitv2-report.md` |
| `D:/tmp/cluster-opus-spec/wave4/mmdev/kitv2-host-build` | 232.93 MiB | `CMakeCache.txt` | `wave4/handoff/DISK-INVENTORY-1124.md`, `wave4/mmdev/sol-kitv2-report.md` |
| `D:/tmp/cluster-opus-spec/wave4/mmdev/pfa2-host-build` | 130.43 MiB | `CMakeCache.txt` | `wave4/mmdev/sol-pfa2-report.md` |
| `D:/tmp/cluster-opus-spec/wave4/next1112/fast_profile4/msvc-out/guards` | 3.66 MiB | `build.ninja` | `wave4/allon/qwen-report.md`, `wave4/archscan/report.md`, `wave4/astraaudit/report.md` (+284) y coord |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/653/src/.audit555-build` | 1.29 MiB | `CMakeCache.txt` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/next1112/CUDABK-RESULT.md`, `wave4/next1112/cudabk-brief.md` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/653/src/.pr567-host` | 1.59 MiB | `CMakeCache.txt` | `wave4/next1112/CUDABK-RESULT.md`, `wave4/next1112/cudabk-brief.md`, `wave4/next1112/review/FIX-NOTES-567.md` |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/655/src/.audit555-build` | 1.29 MiB | `CMakeCache.txt` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/next1112/CUDABK-RESULT.md`, `wave4/next1112/cudabk-brief.md` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/655/src/.pr567-host` | 1.59 MiB | `CMakeCache.txt` | `wave4/next1112/CUDABK-RESULT.md`, `wave4/next1112/cudabk-brief.md`, `wave4/next1112/review/FIX-NOTES-567.md` |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/659/src/.audit555-build` | 1.29 MiB | `CMakeCache.txt` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/next1112/CUDABK-RESULT.md`, `wave4/next1112/cudabk-brief.md` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/659/src/.pr567-host` | 1.59 MiB | `CMakeCache.txt` | `wave4/next1112/CUDABK-RESULT.md`, `wave4/next1112/cudabk-brief.md`, `wave4/next1112/review/FIX-NOTES-567.md` |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/660/src/.audit555-build` | 1.29 MiB | `CMakeCache.txt` | `wave4/merge/br_x-scratch/coord.txt`, `wave4/next1112/CUDABK-RESULT.md`, `wave4/next1112/cudabk-brief.md` (+1) y coord |
| `D:/tmp/cluster-opus-spec/wave4/next1112/recheck/660/src/.pr567-host` | 1.59 MiB | `CMakeCache.txt` | `wave4/next1112/CUDABK-RESULT.md`, `wave4/next1112/cudabk-brief.md`, `wave4/next1112/review/FIX-NOTES-567.md` |
| `D:/tmp/cluster-opus-spec/wave4/next1113/dsexp-private/host` | 10.39 MiB | `CMakeCache.txt` | `wave4/STATUS.md`, `wave4/adaptive/report.md`, `wave4/agentsproj/hlagents-control/phase3-admission-review-resume-task.md` (+7160) y coord |
| `D:/tmp/cluster-opus-spec/wave4/predictor/impl/capture-fix1/build` | 1.67 MiB | `CMakeCache.txt` | `wave4/predictor/impl/phase1/report.md`, `wave4/predictor/impl/predb/report.md` |
| `D:/tmp/cluster-opus-spec/wave4/sessioncache/node/ci-on366r/build` | 2.93 GiB | `CMakeCache.txt` | `wave4/handoff/DISK-INVENTORY-1124.md`, `wave4/handoff/PC-DISK-1125.md` |
| `D:/tmp/codex-qwen27-e2-baseline-native` | 85.85 MiB | `build.ninja` | `wave4/handoff/DISK-INVENTORY-1124.md`, `wave4/handoff/PC-DISK-1125.md`, `wave4/handoff/pc-kit-paths.txt` (+2) |
| `D:/tmp/codex-qwen27-e2-native` | 166.12 MiB | `build.ninja` | `wave4/handoff/DISK-INVENTORY-1124.md`, `wave4/handoff/PC-DISK-1125.md`, `wave4/handoff/pc-kit-paths.txt` (+2) |
| `D:/tmp/codex-qwen27-e2-native/tests/qwen35_host_guards/duplicates` | 280.00 KiB | `build.ninja` | `wave4/agentsproj/hlagents-control/design-review-task.md`, `wave4/agentsproj/hlagents-control/review-rubric.md`, `wave4/archscan/report.md` (+441) y coord |
| `D:/tmp/codex-qwen27-e2-trace-native` | 87.70 MiB | `build.ninja` | `wave4/handoff/DISK-INVENTORY-1124.md`, `wave4/handoff/PC-DISK-1125.md`, `wave4/handoff/pc-kit-paths.txt` (+2) |
| `D:/tmp/cohort-head-build` | 20.72 MiB | `nombre (revisar)` | `wave4/cohort/cohort_lead-REPORT.md`, `wave4/handoff/DISK-INVENTORY-1124.md`, `wave4/handoff/PC-DISK-1125.md` (+1) |
| `D:/tmp/cohort-ink-cbuild` | 494.14 MiB | `CMakeCache.txt` | `wave4/merge/cleanup-1129-pass3.md`, `wave4/next1112/cohort_ink-REPORT.md` |
| `D:/tmp/cohort-ink-wslb` | 1.37 GiB | `CMakeCache.txt` | `wave4/next1112/cohort_ink-REPORT.md` |
| `D:/tmp/dt-bq` | 309.77 MiB | `CMakeCache.txt` | `wave4/next1112/dec_table-REPORT.md` |
| `D:/tmp/ernie_gap-build` | 83.31 MiB | `nombre (revisar)` | `wave4/next1112/ernie_gap-REPORT.md` |
| `D:/tmp/fewrow-cbuild` | 500.34 MiB | `CMakeCache.txt` | `wave4/merge/cleanup-1129-pass3.md`, `wave4/next1112/fewrow_gemm-REPORT.md` |
| `D:/tmp/hy4_lb-hb` | 101.86 MiB | `CMakeCache.txt` | `wave4/next1112/hy4_lb2-REPORT.md` |
| `D:/tmp/ink_cuda4-host` | 47.01 MiB | `CMakeCache.txt` | `wave4/next1112/ink_cuda4-REPORT.md` |
| `D:/tmp/ink_rtx-cbuild` | 575.88 MiB (parcial) | `CMakeCache.txt` | `wave4/merge/cleanup-1129-pass3.md`, `wave4/next1112/disk_c-REPORT.md`, `wave4/next1112/ink_rtx-REPORT.md` (+1) y coord |
| `D:/tmp/loop-core-cuda-base` | 423.58 MiB | `CMakeCache.txt` | `wave4/next1112/ink_train-REPORT.md` |
| `D:/tmp/loop-core-cuda-new` | 495.35 MiB | `CMakeCache.txt` | `wave4/next1112/loop_core-REPORT.md`, `wave4/next1112/loop_core-cuda-new.bat`, `wave4/next1112/loop_core-cuda-tests.bat` |
| `D:/tmp/mixed-graph-cbuild` | 496.58 MiB | `CMakeCache.txt` | `wave4/next1112/mixed_graph-REPORT.md` |
| `D:/tmp/mixed-kernel-cbuild` | 497.19 MiB | `CMakeCache.txt` | `wave4/next1112/mixed_kernel-REPORT.md` |
| `D:/tmp/mixed-why-cbuild` | 496.52 MiB | `CMakeCache.txt` | `wave4/merge/cleanup-1129-pass3.md` |
| `D:/tmp/mm-cuda-M7-bq` | 330.87 MiB | `CMakeCache.txt` | `wave4/next1112/meas_main-rtx.md` |
| `D:/tmp/mm-cuda-M7-build` | 600.44 MiB | `CMakeCache.txt` | `wave4/next1112/meas_main-rtx.md` |
| `D:/tmp/mm-cuda-M7-glm` | 376.89 MiB | `CMakeCache.txt` | `wave4/next1112/meas_main-rtx.md`, `wave4/turbo/meas_main2/rtx/kit/glm-ticket.sh` |
| `D:/tmp/rg-cuda-7067c20-glm` | 364.16 MiB | `CMakeCache.txt` | `wave4/next1112/rec_guard/rtxkit/glm-ticket.sh` |
| `D:/tmp/rtx15-bq` | 323.90 MiB | `CMakeCache.txt` | `wave4/next1112/rtx15-REPORT.md`, `wave4/next1112/rtx15-STATE.md` |
| `D:/tmp/rtx15-build` | 839.69 MiB | `CMakeCache.txt` | `wave4/next1112/rtx15-REPORT.md`, `wave4/next1112/rtx15-STATE.md`, `wave4/next1112/rtx15b-STATE.md` |
| `D:/tmp/rtx15b-bq` | 323.97 MiB | `CMakeCache.txt` | `wave4/next1112/rtx15b-STATE.md` |
| `D:/tmp/rtx_common2-ctl-wsl` | 73.93 MiB | `CMakeCache.txt` | `wave4/next1112/rtx_common2-REPORT.md` |
| `D:/tmp/rtx_common2-group-wsl` | 20.11 MiB | `CMakeCache.txt` | `wave4/next1112/rtx_common2/group-NOTE.md` |
| `D:/tmp/rtx_common2-wsl` | 81.62 MiB | `CMakeCache.txt` | `wave4/next1112/rtx_common2-REPORT.md` |
| `D:/tmp/scl-bind-cbuild` | 900.27 MiB | `nombre (revisar)` | `wave4/next1112/scl_bind-REPORT.md` |
| `D:/tmp/scl-dev-cbuild` | 97.65 MiB | `nombre (revisar)` | `wave4/merge/cleanup-1129-pass3.md`, `wave4/next1112/scl_dev-STATE.md` |
| `D:/tmp/sp_all-hb` | 28.61 MiB | `CMakeCache.txt` | `wave4/next1112/sp_all-REPORT.md` |
| `D:/tmp/sp_all-ihb` | 30.78 MiB | `CMakeCache.txt` | `wave4/next1112/sp_all-REPORT.md` |
| `D:/tmp/srvcli-build` | 293.72 MiB | `CMakeCache.txt` | `wave4/merge/srvcli-REPORT.md` |
| `D:/tmp/tmafix-build` | 182.91 MiB | `nombre (revisar)` | `wave4/merge/tmafix-REPORT.md` |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-lut2-data/artifacts/base/build-lut2` | 36.00 KiB | `CMakeCache.txt` | `wave4/cleanup-c1-builds.txt`, `wave4/diskcull/cluster1-detail.txt` |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-lut2-data/artifacts/perm/build-lut2-perm` | 20.00 KiB | `CMakeCache.txt` | `wave4/cleanup-c1-builds.txt`, `wave4/diskcull/cluster1-detail.txt` |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-lut2-data/artifacts/prefetch/build-lut2-prefetch` | 20.00 KiB | `CMakeCache.txt` | `wave4/cleanup-c1-builds.txt`, `wave4/diskcull/cluster1-detail.txt` |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-r2-data/night/artifacts/staged/build-staged` | 20.00 KiB | `CMakeCache.txt` | `wave4/cleanup-c1-builds.txt` |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-split3-data/cluster1/build-qualification-v04-moe-cooperative/inspection` | 1.47 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-split3-data/cluster1/build-qualification-v04-moe-overlap/inspection` | 1.46 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-split3-data/cluster2/build-qualification-v04-moe-cooperative/inspection` | 1.47 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-split3-data/cluster2/build-qualification-v04-moe-overlap/inspection` | 1.46 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-r3/reports/tp-moe-split3-data/profile/build-qualification-v04-moe-profile/inspection` | 1.46 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-lut2-data/artifacts/base/build-lut2` | 36.00 KiB | `CMakeCache.txt` | `wave4/cleanup-c1-builds.txt`, `wave4/diskcull/cluster1-detail.txt` |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-lut2-data/artifacts/perm/build-lut2-perm` | 20.00 KiB | `CMakeCache.txt` | `wave4/cleanup-c1-builds.txt`, `wave4/diskcull/cluster1-detail.txt` |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-lut2-data/artifacts/prefetch/build-lut2-prefetch` | 20.00 KiB | `CMakeCache.txt` | `wave4/cleanup-c1-builds.txt`, `wave4/diskcull/cluster1-detail.txt` |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-r2-data/night/artifacts/staged/build-staged` | 20.00 KiB | `CMakeCache.txt` | `wave4/cleanup-c1-builds.txt` |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-split3-data/cluster1/build-qualification-v04-moe-cooperative/inspection` | 1.47 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-split3-data/cluster1/build-qualification-v04-moe-overlap/inspection` | 1.46 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-split3-data/cluster2/build-qualification-v04-moe-cooperative/inspection` | 1.47 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-split3-data/cluster2/build-qualification-v04-moe-overlap/inspection` | 1.46 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |
| `D:/tmp/trellis-amd/wt-tp-moe-split3/reports/tp-moe-split3-data/profile/build-qualification-v04-moe-profile/inspection` | 1.46 MiB | `CMakeCache.txt` | `wave4/allon1112/kit/tp/tp32k.txt`, `wave4/arch/ARCH-STUDY.md`, `wave4/astraaudit/report.md` (+1237) y coord |

</details>

<details>
<summary>Almacenes Git auxiliares que se conservan</summary>

| Ruta | Tamaño | HEAD | Clase por contenido | Evidencia |
| --- | ---: | --- | --- | --- |
| `D:/tmp/agyB-git` | 1.39 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/agyD-meta.git` | 3.12 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/agym.git` | 1.79 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/auditopen-local/repo.git` | 736.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas2a-meta` | 1.41 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas2b-meta` | 1.30 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas3a-git` | 1.78 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas3b-git` | 2.62 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas_gemma-meta.git` | 1.19 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas_ink-meta` | 1.49 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas_kern-fast.git` | 740.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas_kern-local.git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/bas_kern.git` | 1.59 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bas_moe-local.git` | 2.03 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/batchall-git` | 1.29 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/brfold0-git` | 1020.00 KiB | `f8fbe1097501` | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/brfold1-meta.git` | 1.55 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/brfold2-git` | 1.16 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/brfold4.git` | 3.25 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/bx_cuda-git` | 1.49 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bx_cuda2-git` | 44.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bx_ernie-git` | 1.05 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bx_pair-git` | 1.19 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/bx_pair2.git` | 780.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/ciruchk-git` | 1.11 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/cluster-opus-spec/brclean-1129-267aa4dc9ce7475bb999f570959dbc5b` | 61.84 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_sampler2-bundle-verify.git` | 164.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/cluster-opus-spec/wave4/codex/cx_sampler2-local.git` | 780.00 KiB | `bae39a3d385d` | KEEP | 3 fuera de main y READY. sampler: cut shared host row passes and expose serial filters `bae39a3d385d` |
| `D:/tmp/cluster-opus-spec/wave4/devop/imp54/r` | 15.68 MiB | — | KEEP | Historia independiente de Strix. Export complete MiniMax repair base source snapshot 32c7c7a47a75 |
| `D:/tmp/cluster-opus-spec/wave4/merge/toggles-transfer.git` | 1.96 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/dcx_graph-local.git` | 1.14 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/dcx_host_meta.git` | 1.04 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/dcx_review.git` | 4.67 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/dcx_spec.git` | 1.42 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/docs14-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/docs14-worktree-admin` | 1.14 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/drf_dflash-git` | 44.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/drf_dspark-git` | 780.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/drf_verify-git` | 900.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/drop_dsglm-transfer.git` | 1.45 MiB | `2608cc3d1b0f` | DELETE-OK | 3 por patch-id, p. ej. `2608cc3d1b0f` → `4d91867b938a` |
| `D:/tmp/drop_qflash-git` | 960.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/drsweep-git` | 908.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/dx_draftq-git` | 1.27 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/dx_fastdef.git` | 1.45 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/dx_fuse_meta.git` | 1.09 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/dx_kvread-git` | 1.05 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/dx_moegemv-local.git` | 1.04 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/erniecore-local.git` | 1.02 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/fewrow2-git` | 1004.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/fx-inkserve-meta` | 1.80 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/fx_cuda-git` | 7.21 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/fx_docs-git` | 896.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/fx_folds-original-private-git` | 3.67 MiB | `cfb8c1ee2730` | KEEP-UNTIL-MERGE | READY `cfb8c1ee2730ab5f9e9bdb1f8130a90bf55d55c5`, `08ef1938a20681d79457b1d281f82f39467926fb`, `0f425a0991cab1b12799ec2a39fad28076684e21`, `1a3c504ecd8e6dc2490d7ad4d4137e5d476deb1e`, `26fa54d1934c2bb98ca36b674f5943bc34f4a7e1`, `28ae3764453cf28332a1dab206ea02a058ae0221`, `324688ceb7108eefc34ef4830ee578ec544bb30a`, `34c85a2ae0b082aa22863015d271f2ceb69d66b0` y 21 más en el índice (coord [48605](../../ds41-coord.md#L48605)) |
| `D:/tmp/fx_pfint-git` | 2.45 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/fx_widecopy.git` | 1.11 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/g_o070-transfer.git` | 1.04 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/g_o143-local` | 1.00 MiB | `307de1dce852` | DELETE-OK | 2 por patch-id, p. ej. `307de1dce852` → `fbea84ccc87a` |
| `D:/tmp/g_o254-local` | 68.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/g_o254-meta` | 2.20 MiB | `96c6deac4106` | KEEP | 2 fuera de main y READY. Add a scoped production override for Trellis WMMA tiles `96c6deac4106` |
| `D:/tmp/g_o320-git` | 976.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/glmpf-host.git` | 1.79 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/gpudirect-git.i7k1zf` | 920.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/ink-srv-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/ink_dec-local.git` | 1000.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/ink_dspark-git` | 65.05 MiB | `7962082524f0` | KEEP | 1101 fuera de main y READY. serve cohort session: the owner may declare logprobs and logit transforms too `7edb8045030b`. 111 por patch-id, p. ej. `4737b5a5f889` → `5e3e863982ee`. 19 por árbol Git idéntico |
| `D:/tmp/ink_hw-git` | 1.01 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lb_dense.git` | 1.01 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lb_ink-git` | 43.22 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lb_moe-local.git` | 1.47 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lb_qwen-git` | 1.95 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lint16-git` | 48.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/lint16-store` | 1.34 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/lv_ink-git` | 1.00 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lv_nemo-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/lv_nemo-local.git` | 1.14 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lv_pair-meta.git` | 1.19 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lv_qf-git` | 9.42 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/lv_qf-local.git` | 1.09 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/lvsweep-git` | 764.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/merge-agyE.git` | 1.68 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/merge14c-git` | 2.19 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/mia_hw-git` | 784.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/mia_sw-transfer.git` | 992.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/mixed_taps-git` | 1.49 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/mr_glm-git` | 1.83 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/mr_glm-local.git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/mr_ink-git` | 1.12 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/mr_qflash-git` | 1.87 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/mr_routes-git` | 1.48 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/nvfp4why-git` | 1.45 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/packbits-git-cache` | 892.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/pr1356-git` | 2.71 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/prime-local.git` | 1.86 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/q27_mspf-local.git` | 1012.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/qpipe-git.9G77Te` | 1.35 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/qpipe2-git.Vteoz5` | 1.73 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/readme_cur-git` | 1.06 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/retire_a-git` | 1.01 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/retire_b-local.git` | 1.67 MiB | `597af3a10694` | DELETE-OK | 7 por patch-id, p. ej. `597af3a10694` → `dac7f8c7fabc` |
| `D:/tmp/rg-conformance-meta` | 1.20 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg-hipslots.git` | 1.07 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg-residency-meta` | 1.29 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg-routeprune-meta` | 1.13 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg-sp3-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg-widthgraph-store` | 1.37 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_arena-git` | 28.45 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_cohortbind.git` | 1.18 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg_conformance.git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_cudasp4.git` | 2.73 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_dflash2dev-local` | 1.12 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg_draftgraph-git` | 72.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_draftgraph-local` | 1020.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg_draftrunner-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_draftrunner-meta` | 1.89 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_flashtiles-git` | 1.77 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg_gdnreplay-git` | 1.11 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_hy4panel-git` | 1.15 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg_inkconv-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_inkconv-meta` | 1.23 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_inkkv-git` | 3.92 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_keyedsample-git` | 1.14 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_lanekv-git` | 1.00 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg_longkv-meta.git` | 1.00 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg_mxfp8.git` | 1.98 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_r1union-git` | 3.36 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_residency-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_routeprune-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_rowmask-git` | 1.04 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_rowsplan-final-git` | 1.14 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_rowsplan-git` | 1.03 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_runahead-git` | 1.32 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_tileplan-git` | 72.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_tileplan-meta` | 1.02 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_verifycost-meta` | 1.50 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_w4a4moe-meta` | 1.80 MiB | `5ecb961029ea` | KEEP | 1 fuera de main y READY. Gate grouped MoE prefill operand selection by sealed bands `d2a73d972e54`. READY `5ecb961029eaf142cde947db0abf775fd9289c32` (coord [48458](../../ds41-coord.md#L48458)) |
| `D:/tmp/rg_w6draft-git` | 1.12 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rg_weightdata-git` | 44.00 KiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/rg_widecopy.git` | 1.35 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/rival_gap-git` | 1.25 MiB | `abbdbba00699` | DELETE-OK | 4 por patch-id, p. ej. `abbdbba00699` → `00eecf63fd23` |
| `D:/tmp/samp_t-meta` | 2.75 MiB | `bf1224d3284f` | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/shortpf-store` | 1.41 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/spec_layout-local.git` | 5.76 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/srvcli-git` | 1.63 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/srvcli-git.hYR8lJ` | 764.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/stackA-objects.git` | 9.60 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/stackB.git` | 8.63 MiB | — | KEEP | 4 fuera de main y READY. test(spec): follow canonical drafter sources in host audits `98662d16c304`. 9 por patch-id, p. ej. `41e8c63d25b2` → `d8135569b065` |
| `D:/tmp/tests_cov-transfer.git` | 2.14 MiB | — | KEEP | HEAD sin commit y sin refs o reflogs con commits |
| `D:/tmp/tmafix-local.git` | 896.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/vllm_pair-git` | 940.00 KiB | — | DELETE-OK | Todas las puntas alcanzables en la base |
| `D:/tmp/wslfails.git` | 1.50 MiB | — | DELETE-OK | Todas las puntas alcanzables en la base |

</details>

<details>
<summary>Registros de worktree cuya ruta está ausente</summary>

| Ruta | HEAD del registro | Almacén |
| --- | --- | --- |

</details>

<details>
<summary>Índice de SHA READY localizados</summary>

| SHA | Registro de coordinación |
| --- | --- |
| `0388813db05ecc2dc7ae2cbfbcbc0d22105e945b` | [48447](../../ds41-coord.md#L48447) |
| `042f27ebb3405d65f399762e831109e0ee5a1688` | [48605](../../ds41-coord.md#L48605) |
| `0598c4fb2be1f5feaa28b30f8ff6498885ec73f7` | [48605](../../ds41-coord.md#L48605) |
| `0819e6e18645c312facd17023da02f6c0e1dd0ec` | [48605](../../ds41-coord.md#L48605) |
| `0886ae8de9fb1b8e820423ec38dda88187fb2a16` | [48605](../../ds41-coord.md#L48605) |
| `08ef1938a20681d79457b1d281f82f39467926fb` | [48605](../../ds41-coord.md#L48605) |
| `0cb28a544be539bd5946900fb776e6faea3d5907` | [48605](../../ds41-coord.md#L48605) |
| `0d1753d4615d7cf21ec074b0bcfe6ae3053cbbfb` | [48605](../../ds41-coord.md#L48605) |
| `0e55ce89fbf9ef4e58b20d66129aa58ae613c2cb` | [48460](../../ds41-coord.md#L48460) |
| `0f425a0991cab1b12799ec2a39fad28076684e21` | [48605](../../ds41-coord.md#L48605) |
| `1247e480cc4b56e82d7aa707c6ed36aebfaa0c72` | [48442](../../ds41-coord.md#L48442) |
| `12891650ff82ca0fab5a9f01bc3867ef1df95e65` | [48605](../../ds41-coord.md#L48605) |
| `13a758b47aa74ae5bf5a6134236da6f6f0d0431f` | [48453](../../ds41-coord.md#L48453) |
| `13b160d5b0c0a4ef1b65e356489c15ab548ffa5f` | [48638](../../ds41-coord.md#L48638) |
| `1681654e1a0f5447bd11339922f4fdaa28bd6e80` | [48605](../../ds41-coord.md#L48605) |
| `16e5764b05d1320ff017d5e5c095b8f385433a03` | [48464](../../ds41-coord.md#L48464), [48591](../../ds41-coord.md#L48591) |
| `1731a88ece1e6f6ee90f1131ee70246a16aff14e` | [48467](../../ds41-coord.md#L48467) |
| `19c0ad287806e517bb6df6256c4fd7015d6bdbbb` | [48388](../../ds41-coord.md#L48388), [48409](../../ds41-coord.md#L48409), [48460](../../ds41-coord.md#L48460) |
| `1a3c504ecd8e6dc2490d7ad4d4137e5d476deb1e` | [48605](../../ds41-coord.md#L48605) |
| `1a8ed7958b0cf48b950b2a2ac107eaeab7992bed` | [48461](../../ds41-coord.md#L48461), [48500](../../ds41-coord.md#L48500) |
| `1b11c393c61fe81e1f38be36523bd5a130f2f2cf` | [48585](../../ds41-coord.md#L48585) |
| `20b6202613b54a18d7e7996a9ae4ffc639294d49` | [48574](../../ds41-coord.md#L48574) |
| `21685dbebea845ee507e75829f7e07e537a3f243` | [48461](../../ds41-coord.md#L48461), [48500](../../ds41-coord.md#L48500) |
| `22a335a39c6c52fc6983fd7e8ca7d308449370cc` | [48460](../../ds41-coord.md#L48460) |
| `24c05634f70abc338d834f7999b56a4146c59e65` | [48470](../../ds41-coord.md#L48470) |
| `2533ab2fce734896c43af0360447e00461a2c432` | [48574](../../ds41-coord.md#L48574) |
| `26fa54d1934c2bb98ca36b674f5943bc34f4a7e1` | [48605](../../ds41-coord.md#L48605) |
| `28ae3764453cf28332a1dab206ea02a058ae0221` | [48605](../../ds41-coord.md#L48605) |
| `297407b6dd7a510ed3813a27647a9810b0e48455` | [48605](../../ds41-coord.md#L48605) |
| `2995761a3ba368de115c916a5b4653bc29c0b907` | [48409](../../ds41-coord.md#L48409) |
| `2b5f5a7ed04101add89ed1482f305b29d9ee0e87` | [48605](../../ds41-coord.md#L48605) |
| `2be7297c3a190e928bbbfb12f17d1ba764d7dd25` | [48631](../../ds41-coord.md#L48631) |
| `2df910458b241fa48334e6e2b1a97c7dc5f135a7` | [48605](../../ds41-coord.md#L48605) |
| `2ed316f8d553d5ec126adb18aed554abff343d7b` | [48605](../../ds41-coord.md#L48605) |
| `3222e6e811b09ea5d7f7a2d8847387efbc1c3185` | [48605](../../ds41-coord.md#L48605) |
| `324688ceb7108eefc34ef4830ee578ec544bb30a` | [48605](../../ds41-coord.md#L48605) |
| `32cc208556f3be917a8f6ef041afc4d1ab984101` | [48441](../../ds41-coord.md#L48441) |
| `34714050b2aea794fcb492f3e0a95b1f2e27a26e` | [48394](../../ds41-coord.md#L48394) |
| `34c85a2ae0b082aa22863015d271f2ceb69d66b0` | [48605](../../ds41-coord.md#L48605) |
| `364e7035f0937da59f8b688c288da8642ff8ffb3` | [48605](../../ds41-coord.md#L48605) |
| `37c836fbd8206dd9904306771694632181d0183a` | [48460](../../ds41-coord.md#L48460) |
| `386c9b2bb997d42c54efb90e6f0bba7645b9757f` | [48605](../../ds41-coord.md#L48605) |
| `386f246b3c89d7892f015edc29eb233dbbcb6b17` | [48605](../../ds41-coord.md#L48605) |
| `3884f6b7941a53ba0fa3931bb9aa3f47d65e38eb` | [48625](../../ds41-coord.md#L48625) |
| `388abea4df013ae56af25291d1f09cc6aced6dd6` | [48574](../../ds41-coord.md#L48574) |
| `39768fcadd4895efef6b7a32a4faacfe12da04c8` | [48605](../../ds41-coord.md#L48605) |
| `39f1478e3fc81c78ff8bb8efcfd4152e9cc61d2e` | [48409](../../ds41-coord.md#L48409) |
| `401c91e97b7b8a9c8b13205f921005b8e262d282` | [48474](../../ds41-coord.md#L48474) |
| `40e453169924264f91ce9feed2e369f6fc5b48c4` | [48388](../../ds41-coord.md#L48388), [48409](../../ds41-coord.md#L48409), [48460](../../ds41-coord.md#L48460) |
| `428ea8cc44abf74aae9977ac86fcf70d57ba517a` | [48468](../../ds41-coord.md#L48468) |
| `4311580fac7278717599f7d583c102eb27efa509` | [48445](../../ds41-coord.md#L48445) |
| `4869d77cffd1f37a4a83dd46ac405d8de644412d` | [48605](../../ds41-coord.md#L48605) |
| `4a3dce78e79fe8d324a8b0c3a22aa7e9fdcf5f2d` | [48605](../../ds41-coord.md#L48605) |
| `4a4a0ba549a85973cd757aba6660a9d95b8917ee` | [48605](../../ds41-coord.md#L48605) |
| `4cd0eb45468e23cd7bee262c001c1233cdc7e3f8` | [48462](../../ds41-coord.md#L48462) |
| `4e3686d18cfb1039284b63efb634a09603458ddd` | [48605](../../ds41-coord.md#L48605) |
| `4eb4ea10472b4b691a8105f124cc844749b44c2e` | [48585](../../ds41-coord.md#L48585) |
| `4f008ff1807f9e752d1b36d62b10dc285bf9136b` | [48585](../../ds41-coord.md#L48585) |
| `50bac8809f9c1a36e20d327ebd68de671505df51` | [48474](../../ds41-coord.md#L48474) |
| `514e88a867a14d67acbc6d574b5c4af26ea2d2a4` | [48605](../../ds41-coord.md#L48605) |
| `53e00f7ae450588c462c127ed7d2a4c754bc0035` | [48605](../../ds41-coord.md#L48605) |
| `56e6866fef67246fc8c67834c559dc080b056f6a` | [48426](../../ds41-coord.md#L48426) |
| `5849ec6c84966f2fc78d8936b3fcaa856aeb3b39` | [48578](../../ds41-coord.md#L48578), [48622](../../ds41-coord.md#L48622) |
| `58d2d01f8f213db4f66836b8c226768460e56ec7` | [48395](../../ds41-coord.md#L48395), [48409](../../ds41-coord.md#L48409) |
| `5916d43d9119a07d0d8e777dbe530dcdf217d632` | [48605](../../ds41-coord.md#L48605) |
| `5a6ef4b7ce591dd4ae280a0bdd5bc5e209323f3d` | [48605](../../ds41-coord.md#L48605) |
| `5a764979c44cebed71e9d276cd53d45a2faaf0e7` | [48605](../../ds41-coord.md#L48605) |
| `5b7916bd64f7aabe3524394a6ad1d8ddd1994e2e` | [48605](../../ds41-coord.md#L48605) |
| `5c3c7c2f705978340e33cda9701c22456cef4353` | [48574](../../ds41-coord.md#L48574) |
| `5e8ede2bb1e0fca3ad26ba1799601e340627f5fa` | [48402](../../ds41-coord.md#L48402), [48409](../../ds41-coord.md#L48409) |
| `5ecb961029eaf142cde947db0abf775fd9289c32` | [48458](../../ds41-coord.md#L48458) |
| `64c30071f1fce32c1b08ea19950a2235cede0e27` | [48574](../../ds41-coord.md#L48574) |
| `64eac6943bf55f119bdad02d82bc0b3e2fd7ba33` | [48605](../../ds41-coord.md#L48605) |
| `654e6f22db0b6924afbb1b570d5090825233d60d` | [48460](../../ds41-coord.md#L48460) |
| `657dae0eb7976f967c87a30cd53b42b1dd1e3383` | [48605](../../ds41-coord.md#L48605) |
| `6775a9cd539a06903a03015aa76b9798fcebd19c` | [48605](../../ds41-coord.md#L48605) |
| `67ec657af56c5fe6289474eecc3f2fdd7830fa50` | [48574](../../ds41-coord.md#L48574) |
| `6901600b8156afa04b589e0eaaf400509355d321` | [48574](../../ds41-coord.md#L48574) |
| `6aa5ee4779b5e3fcfb4b50819e239cd52b07839a` | [48550](../../ds41-coord.md#L48550), [48622](../../ds41-coord.md#L48622) |
| `6ad827ec3106df7c5c5e18597c88f2d6d5cb32a5` | [48605](../../ds41-coord.md#L48605) |
| `6c1871807378f84fb2a9c4f9d1042610de04a029` | [48605](../../ds41-coord.md#L48605) |
| `6ee757a6fe4148e122ee5398affe817a9d494421` | [48467](../../ds41-coord.md#L48467) |
| `6f42bf48071ee947b604a8d398dc58cab034513b` | [48443](../../ds41-coord.md#L48443) |
| `711bbeb9ba0582021d84e0dac621e2cb5062f520` | [48625](../../ds41-coord.md#L48625) |
| `7947e77e1e68728a0cf468e4fe468e03e147fb33` | [48605](../../ds41-coord.md#L48605) |
| `7ae3e7191220c9475f9840a586c6a47cdbf0e637` | [48638](../../ds41-coord.md#L48638) |
| `7d740d6ecf83933a03455ed71a42fc6e37897d79` | [48605](../../ds41-coord.md#L48605) |
| `7dba967f30b3db2473123326a6cd2f3f15db8eb2` | [48574](../../ds41-coord.md#L48574) |
| `7e78834094506cbf916976c687b53fbd1a35a2a1` | [48409](../../ds41-coord.md#L48409) |
| `8005368778bcdbc27726aadfcce24d8c563a5304` | [48605](../../ds41-coord.md#L48605) |
| `81ad12d1ae0765791d02f7593d6ac2a1cc50863c` | [48625](../../ds41-coord.md#L48625) |
| `83ef446dc54869aac5109484a8c65b53053d9685` | [48421](../../ds41-coord.md#L48421) |
| `84f56224b7b2c4e56d2fbb92470ea7cf74cc71fe` | [48474](../../ds41-coord.md#L48474) |
| `86ff38c1f9baac385df62fdaea7141629d0b215e` | [48694](../../ds41-coord.md#L48694) |
| `8707500cd61c15e010b96a5d7371f7b0d8e24f79` | [48605](../../ds41-coord.md#L48605) |
| `8741e1e1d278d9ee17dca131983bf7e3843ba562` | [48605](../../ds41-coord.md#L48605) |
| `8aa1470dd13b7dde54d2f70c188c6a71fd639dc1` | [48410](../../ds41-coord.md#L48410) |
| `8c4285a4cc2aebf5130a23f239422d12cc5cc939` | [48468](../../ds41-coord.md#L48468) |
| `8d8cbc82065bcd14dfc9484e75f8dd53ed3130a6` | [48605](../../ds41-coord.md#L48605) |
| `8dcfe265f4e049b458513aec1ba4ccb1288fd54a` | [48625](../../ds41-coord.md#L48625) |
| `90cd0941f330ddb6021be5481eaa2ab699b6d0d5` | [48588](../../ds41-coord.md#L48588) |
| `9155e4ef0d60ca989fb3711773ba0b8ffd68ac2d` | [48605](../../ds41-coord.md#L48605) |
| `91656a742dda11dd38fc66bb4f3dfe29b9fbdd97` | [48574](../../ds41-coord.md#L48574) |
| `926ec3fb53c12a44aca5647829e319693c53b6fb` | [48605](../../ds41-coord.md#L48605) |
| `92ecf514af6c1990be382c62d6c9c05bb51261b6` | [48638](../../ds41-coord.md#L48638) |
| `941c4fe06d73acdada0653b6b8dad066f4332954` | [48432](../../ds41-coord.md#L48432) |
| `97ab514f6e290b0648146dba4818910c7ae9399e` | [48605](../../ds41-coord.md#L48605) |
| `98cb922840db958b65f192a0dc38a37e898f5128` | [48585](../../ds41-coord.md#L48585) |
| `9b18967e02e7227acec7b05231b74dc801126e2e` | [48429](../../ds41-coord.md#L48429) |
| `9b834b89b614fd1a0c0437853af8cd0742d1865a` | [48605](../../ds41-coord.md#L48605) |
| `9c4bd52c79826ceebea9954505f4b58b8569885a` | [48460](../../ds41-coord.md#L48460) |
| `9c8ea877a5c55a3938d67a6e0d05ecc336a256fd` | [48605](../../ds41-coord.md#L48605) |
| `9da00b839eebe6315881becb47e1846ce2420a31` | [48631](../../ds41-coord.md#L48631) |
| `9f7ad23c328303e4dea1aa11d3e73882ed8c3d95` | [48465](../../ds41-coord.md#L48465), [48638](../../ds41-coord.md#L48638) |
| `a14f320c2758cab2bc0184a4172f1f30499e914a` | [48550](../../ds41-coord.md#L48550), [48622](../../ds41-coord.md#L48622) |
| `a26fbabc568c7480cd0e4d8a3750bbaa602b0484` | [48605](../../ds41-coord.md#L48605) |
| `a4c0ed62f1becee7ccd76d3b26595a90fb9eafaf` | [48605](../../ds41-coord.md#L48605) |
| `a67f16670ee494241d15764c423d6374396c7940` | [48605](../../ds41-coord.md#L48605) |
| `a6f98b40cbf383dc99ebede61ad639149946089f` | [48605](../../ds41-coord.md#L48605) |
| `a7274d68d9f3d5b1e6121c60320b62f1510dea3c` | [48605](../../ds41-coord.md#L48605) |
| `a74e5dac1d6fded354136c1a32a2b5de87ae61fe` | [48574](../../ds41-coord.md#L48574) |
| `a79926886bf6f3e8b5647d26a5eaac055cddd2e9` | [48605](../../ds41-coord.md#L48605) |
| `a8e5a57a1d01bc3d0f7b8dd41970b8f093a97749` | [48574](../../ds41-coord.md#L48574) |
| `a9e3c3150fb6e6abba31208a82c76cfeb6c13807` | [48605](../../ds41-coord.md#L48605) |
| `aa28ee60637bf78137c2a8006c64f5151c13b8d4` | [48605](../../ds41-coord.md#L48605) |
| `acd308b565e8c1c4ddc407c4856ebb19f3fe5d65` | [48625](../../ds41-coord.md#L48625) |
| `ad20e4b9dbbdfcf50aa3495719cb8f1beb4cbdd2` | [48479](../../ds41-coord.md#L48479) |
| `ad538b894c6414ef13778989cfb503045c62bc08` | [48574](../../ds41-coord.md#L48574) |
| `aec09b81e390a42c6a3a275a4fcd93ea8ac8e537` | [48490](../../ds41-coord.md#L48490), [48500](../../ds41-coord.md#L48500) |
| `afb2afe49a8adef222045ed8544835e8377b90ba` | [48474](../../ds41-coord.md#L48474) |
| `b1e9d5fa2d0ff71d6a5f635cce0272c737f93556` | [48605](../../ds41-coord.md#L48605) |
| `b3ca306b5e8f64d4d78f7983debb1225fc922722` | [48550](../../ds41-coord.md#L48550), [48622](../../ds41-coord.md#L48622) |
| `b4457f45ae14886384472e0316e24e00ba985089` | [48418](../../ds41-coord.md#L48418) |
| `b584d8181c7ed9851b729aa7a90ba33ff786444a` | [48631](../../ds41-coord.md#L48631) |
| `b5ad7e2d9a3018b593f4c347d0fdd977e3dc748d` | [48605](../../ds41-coord.md#L48605) |
| `b63db4abc470e1d37ddc9b715c4c2a045408dfb9` | [48716](../../ds41-coord.md#L48716) |
| `b7761ebebcd98dd89efe57540df2ed0323d93ec5` | [48605](../../ds41-coord.md#L48605) |
| `b8a5151a583271f402682660f57fe96ae6a9c7e3` | [48408](../../ds41-coord.md#L48408), [48409](../../ds41-coord.md#L48409) |
| `b8e3703c7a73d74c5fb77288d321bec95f4a3e1f` | [48467](../../ds41-coord.md#L48467) |
| `b8ead6696c6250b103d4e46acec60bd2a8aeef7f` | [48622](../../ds41-coord.md#L48622) |
| `ba63df9483891e62402d27bc1b26392799cdcfc7` | [48420](../../ds41-coord.md#L48420) |
| `ba7662782787842044da2f39126d21b3989e5a96` | [48605](../../ds41-coord.md#L48605) |
| `bb5a3009046aa294fe543865a46e41044730a429` | [48394](../../ds41-coord.md#L48394) |
| `bc91e1a374e3cd65ba320361e1fa346c5de9a35f` | [48605](../../ds41-coord.md#L48605) |
| `bf3f482f5e6c3611209afe8efed72976ffd45feb` | [48574](../../ds41-coord.md#L48574) |
| `c01fdae6acd4f05f0d7492d7b3eab89deac50e2b` | [48605](../../ds41-coord.md#L48605) |
| `c08473e009bd596f1c5867b142d2fd4a4bb5860f` | [48407](../../ds41-coord.md#L48407), [48409](../../ds41-coord.md#L48409) |
| `c16197f06606fb58f93304db63aaa2ea42b0953f` | [48585](../../ds41-coord.md#L48585) |
| `c3e05c0f745d130ac71ebfa55bde0f788daab83b` | [48574](../../ds41-coord.md#L48574) |
| `c3fc48d8270dad5ab5b4e4c2a6d69794a578794a` | [48394](../../ds41-coord.md#L48394) |
| `c53a627c10a2395f18ea33858fa87d60f2d5c45e` | [48400](../../ds41-coord.md#L48400), [48409](../../ds41-coord.md#L48409) |
| `c573176a7d2a346575ec96fa138bc0699bb683c2` | [48605](../../ds41-coord.md#L48605) |
| `c66c16d7b3d4dcd739ccfa07d1a91b69d0a0c968` | [48605](../../ds41-coord.md#L48605) |
| `c6efeb6a8f2a01d751ff0681aad335bb1b305410` | [48605](../../ds41-coord.md#L48605) |
| `c78ff907e6a17705969c39b85db7256eabf2b008` | [48605](../../ds41-coord.md#L48605) |
| `c7ef1e98921be1b59eba5d6047cca2814a389814` | [48574](../../ds41-coord.md#L48574) |
| `c88ca3aea584a1594bbfb82d64dfbd05b27ff2a9` | [48605](../../ds41-coord.md#L48605) |
| `c8a7934f116fbe9a1982e621d668ba22ac93ca32` | [48631](../../ds41-coord.md#L48631) |
| `c8ad4da913f63196d48f115d7b121bc3df5f0f81` | [48422](../../ds41-coord.md#L48422) |
| `c9fac90f2d07bcdfa8872127073ea205be9b8e61` | [48605](../../ds41-coord.md#L48605) |
| `cba87c8f03f4d97c38895c449838f8b2d911410c` | [48605](../../ds41-coord.md#L48605) |
| `cd07a77884e6bc3df182e96f239176c3d3929801` | [48574](../../ds41-coord.md#L48574) |
| `cd23bed87e77884294d7248a8bf0ff5660ba97f6` | [48574](../../ds41-coord.md#L48574) |
| `cd4331bf1267c43e02d85f299ace16639ce586c2` | [48435](../../ds41-coord.md#L48435) |
| `cfb8c1ee2730ab5f9e9bdb1f8130a90bf55d55c5` | [48605](../../ds41-coord.md#L48605) |
| `d2cf41aac8f5051a31af0ac5cb339cecabaffbc1` | [48436](../../ds41-coord.md#L48436) |
| `d5391a0ceb3e84aca4372b836d8950a34e8a8c27` | [48457](../../ds41-coord.md#L48457) |
| `d5890f9d34504ced0e510dd03b6f281fe742d1d8` | [48585](../../ds41-coord.md#L48585) |
| `d70616a8cc7e19728950f8455d7f2a60c0c498a4` | [48435](../../ds41-coord.md#L48435) |
| `d71ccf7c9e88c6629d57be772803eb673c411f8c` | [48605](../../ds41-coord.md#L48605) |
| `d74788eed442a31be6e7460d575a926b5650d6fc` | [48605](../../ds41-coord.md#L48605) |
| `d803fcf6404c723dfda8cd4f8e07fc361f3403c9` | [48605](../../ds41-coord.md#L48605) |
| `da5ace83793246f79ff5c616d75753421163eaf2` | [48605](../../ds41-coord.md#L48605) |
| `dc847a17c91de94273f204f8e9355b1770442c9e` | [48574](../../ds41-coord.md#L48574) |
| `dd9ff7112599a97db839482ae8367f56f0f508cb` | [48591](../../ds41-coord.md#L48591), [48605](../../ds41-coord.md#L48605) |
| `df2d7eb39948a766e45c148b4cb90278fdeb2dc7` | [48442](../../ds41-coord.md#L48442) |
| `dfdbc0c575698542c87daa203ec7676f0b09dd49` | [48631](../../ds41-coord.md#L48631) |
| `e2480b17add88e4fa967a2dfc95ea621d06aa074` | [48585](../../ds41-coord.md#L48585) |
| `e2f2ab69139c95915b8a6ca048717dfa92d74de6` | [48585](../../ds41-coord.md#L48585) |
| `e484077df99708bd651711707395f3dbe983a138` | [48605](../../ds41-coord.md#L48605) |
| `e72a0986f75e0a9733e4b747d1dcbe53a791bd12` | [48605](../../ds41-coord.md#L48605) |
| `ea8b627bc6f42280dcbd47118c1b834178a22a73` | [48605](../../ds41-coord.md#L48605) |
| `ed6b4323bf176b49eb282686813523b5aa933963` | [48605](../../ds41-coord.md#L48605) |
| `ee08fcacf663ede120b239d515a45a0936d5c8ad` | [48605](../../ds41-coord.md#L48605) |
| `f01be5d5d57a3ebceefe2f5b3f19e19954266cd1` | [48574](../../ds41-coord.md#L48574) |
| `f16ad614e88d4c58d5f6d1aa6b1abe300d30bd0b` | [48574](../../ds41-coord.md#L48574) |
| `f1cf33483aee439399cea1ccd85055d52cdc236a` | [48605](../../ds41-coord.md#L48605) |
| `f5ed56b35b74311c094f8a371f993fc8e54f9e34` | [48605](../../ds41-coord.md#L48605) |
| `f7036890e781a5c5b491d3b578a6ed536ceb8b16` | [48567](../../ds41-coord.md#L48567) |
| `f7d311c0ec43ffeb8d95ad68247cae076372f6cb` | [48605](../../ds41-coord.md#L48605) |
| `f86491ff0de11bad880742800684b0084e6d8868` | [48408](../../ds41-coord.md#L48408), [48409](../../ds41-coord.md#L48409) |
| `f91231ca9bb271f1566de1771e991d664af60a18` | [48605](../../ds41-coord.md#L48605) |
| `fa97f27b3514de2eebddf682f65054f191cdfd80` | [48605](../../ds41-coord.md#L48605) |
| `fa9eaf125bd0099c3e9a274f5adf2d9ec05d1328` | [48574](../../ds41-coord.md#L48574) |
| `fda31840f3f13b15a04c8149bba4ab9e0440ec4d` | [48454](../../ds41-coord.md#L48454), [48638](../../ds41-coord.md#L48638) |

</details>

La copia Git local es shallow. El límite visible es `9aa96d512691a7ccfb18ab0b205ee92e3a54adaf`. La base aporta 3.601 commits alcanzables y 2.703 entradas de patch-id calculadas. Se obtuvieron 6.785 patch-ids de commits externos a la base o del lote READY. Cinco commits quedaron sin patch-id utilizable y sus rutas permanecen en KEEP.
