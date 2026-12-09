# Self-contained prompt: finish the vLLM v0.35.0 port and play it A-B-A (suite de la session du 2026-12-09)

Lancement : dans un NOUVEL onglet Claude du workspace VS Code `~/Development/harness-spark.code-workspace`
(premier dossier aiko-agent-harness), coller `execute ~/Development/qwen38-v035-port/NEXT-port-v0350-and-aba.md`.
MacBook UNIQUEMENT : le port, la worktree et les donnees de replay vivent ici. Etat de 2026-12-10 00:4x UTC,
reecrit sur place.

MISE A JOUR 00:4x : le port est FINI (commit 7e56330, pousse ; temoin 47 OK, 0 FAIL dans l'image sur le
Spark, sur la branche et sur ~/essai-v0350). La chaine de l'A-B-A est LANCEE (nohup caffeinate, journal
`scripts/spark/results/aba-v0350-1209.log`, progression dans le scratch `aba-v0350.progress`) : garde
couleur puis garde repos (deux echantillons a 60 s, deadline 01:45 Paris, sinon rc=spark-busy), puis
passage 1 (A, B, A') et passage 2 (B2). PUBLIC_REPO est pose sur le clone SERVI
`~/Development/qwen38-v034-served`. Les etapes 1 de ce prompt sont faites ; le reste (etapes 2 a 4, le
tableau, le journal, le terrain Qwen4) reste valable.

Besoin : le port v0.35.0 est ecrit mais incomplet (8 fichiers restent a porter a la main) ; le GO du
proprietaire (2026-12-09, questions interactives) est : porter et jouer l'A-B-A, preparer le terrain Qwen4.
Hors perimetre : adopter 0.35.0 comme defaut (nouveau GO), toucher au service servi hors de la chaine,
installer quoi que ce soit sur le Spark.

## 0. Regles de travail

| regle | detail |
|---|---|
| machine | le MacBook ; Spark `100.100.9.40` (repli `192.168.1.55`), user `kupham`, cle `~/.ssh/id_rsa` |
| langue | reponses en anglais (ou francais si le proprietaire ecrit francais) ; heures a lui en heure de Paris ; fichiers en anglais ; pas d' tiret demi-cadratin |
| gates | questions interactives, une a la fois, option recommandee en premier |
| git | commits par chemin explicite, message par `git commit -q -F - <<'MSG'` ; worktree `~/Development/qwen38-v035-port` (branche `v0.35-port`) ; JAMAIS de stash ni de reset dans une arbre partage ; pushes du harness autorises (2026-12-03) |
| secrets | jamais lire un `.env` (un guard refuse) ; la cle par NOM seulement |
| service | jamais relancer le servi hors du runner et de son trap |
| methode du port | `python3 /private/tmp/claude-501/s/154440432053/scratchpad/hf-watch/replay.py` : merge-file (base 0.34, notre 0.34, la 0.35), garde-fous : clean sans geste = conflit ; ligne amont 0.35 perdue = rejete. Les conflits restent EN BASE 0.35. |

## 1. Ou on est (mesure 2026-12-09, 22:5x UTC)

| repo | commit | contenu |
|---|---|---|
| recipe `qwen38-v035-port` (branche `v0.35-port`) | cc4ea17 | qsa.py retire du montage, deux shadow files supprimes, temoin retabli |
| recipe | 7d19146 | python3.14 : VP, prepare.sh, les tests |
| recipe | a12320e | le premier recut (14 fichiers nets via le replay rejoue 22:5x, NON committe : voir etape 1) |
| harness origin/main | 00a8f0f8 | variante v0350-port du trial (lot 25) |
| Spark | sert 0.34 B2 (0ab006d), verifier 44 OK ; image v0.35.0 tiree (digest 626d4b15) ; ~/essai-v0350 = worktree rsyncree, noyau _C_det.so construit, vocabulary copie |

Etat du port (replay rejoue 22:5x, 14 nets ecrits, 8 en base = restants) : la liste ci-dessous etait
l'etat 21:0x, elle a change ; relire la derniere sortie du script AVANT de porter quoi que ce soit.
Proprietes attendues : `cd ~/essai-v0350 && IMAGE=vllm/vllm-openai:v0.35.0 bash tests/overlay-import.sh`
sur le Spark ; a 23:1x : 3 FAIL (les trois de l'overlay PLE : la classe mappee, sa selection AVANT
disk_offload/cpu_offload, le prefetch de l'etat du modele ; + le scanner EOS dont la check de sha a ete
remplacee par une check de texte).

| overlay | fichier | etat |
|---|---|---|
| cache-det | v1/core/sched/scheduler.py | CONFLIT 1 : la ligne `block_size = self.cache_config.block_size` de la frontieres de prefill (notre geste = `self.block_size` ; la base 0.35 a ajoute `ckpt_block_size` et `get_reusable_prefix_length`) |
| cache-det | models/qwen4_exp/nvidia/ops/qsa_indexer.py | CONFLIT 1 : le branchement QSADET (notre 0.34 : `VLLM_QSA_DET_TOPK` -> `torch.ops._C_det.persistent_topk`, lib par `VLLM_QSA_DET_LIB`, jamais en dur) autour du `use_cooperative_topk` nouveau |
| prefill-ckpt-optout | model_executor/layers/mamba/abstract.py | CONFLIT 1 : l'early return sous `VLLM_DGX_SPLIT_PREFILL` ; la base a scinde la fonction (`_get_mamba_checkpoint_alignment_info` -> `return None, False`) |
| tool-parser | entrypoints/openai/responses/serving.py | CONFLIT 1 : nos gardes de reponse dans la forme 0.35 (`maybe_filter_parallel_tool_calls`) |
| tool-parser | parser/engine/parser_engine.py | CONFLIT 2 : nos hooks dans la forme 0.35 (`_hold_open_value`, `_emit_arg_deltas`) |
| ple-checkpoint-mapped | config/engram.py | CONFLIT 4 : PORTE A LA MAIN PAR LE LEAD (valider : `and not self.checkpoint_mapped` dans resolve_dp_shared_memory, la validation CUDA/architecture) |
| ple-checkpoint-mapped | models/qwen4_exp/nvidia/model_state.py | CONFLIT 1 : le prefetch des pages par passe (PagePrefetcher), apres `stage_host_rows` amont |
| ple-checkpoint-mapped | models/qwen4_exp/nvidia/ngram_embedding.py | CONFLIT 5 : la classe mappee, `resolve_checkpoint_files`, `record_incoming_shard` dans la boucle generalisee des shards ; la SELECTION deja portee par le lead (branche en tete) |

## 2. Decision du proprietaire, a garder

| decision | heure (UTC) | ou |
|---|---|---|
| « Porter et jouer l'A-B-A » ; « Preparer le terrain Qwen4 » ; pousser le journal | 2026-12-09 20:5x | journal de veille (section 2026-12-09), variantes 0350-port et 0350-port-nockpt |

## 3. Etapes

### Etape 1 : finir le port (sur place, puis temoin)

1. Relire la sortie du replay (22:5x) et la liste ci-dessus ; `git -C ~/Development/qwen38-v035-port status`
   dans la worktree.
2. Porter les 7 fichiers restants (engram.py : relire seulement), un a un, avec `diff -u base034 overlay034`
   comme source du geste ; marque `# Aiko Academy (port v0.35.0): ...` ; aucune ligne amont 0.35 perdue
   (verifier chaque fichier par `diff` contre sa base). Les agents SDK (Opus, credit API, outils read+code,
   JAMAIS Bash) peuvent porter : brief dans le scratch (`brief-port-confits.md`, `brief-port-ple2.md`).
3. Sur le Spark : rsync `patches/` (par contenu, jamais `patches/` dans `patches/`), puis
   `cd ~/essai-v0350 && IMAGE=vllm/vllm-openai:v0.35.0 bash tests/overlay-import.sh` : 0 FAIL.
4. Rejouer les temoins de la branche : `tests/serve-print.sh`, `tests/image-defaults.sh`,
   `tests/overlay-import.sh` (via le Spark).
5. Commit par chemins explicites dans la worktree, message qui dit quels fichiers sont portes comment.
   La base des overlays dans `serve/image-base.sha` est deja sur 0.35.0 ; les fichiers PORTES different
   de cette base par design (c'est notre overlay) : `serve.sh --check` a verifier passe = le controle des
   fichiers NON montes (le noyau `_C_det.so`, le shim).

Fait quand : le temoin est vert dans l'image, le commit existe sur `v0.35-port`, `git status` propre.

### Etape 2 : l'A-B-A (GO deja donne : fenetre 23:30-03:00 Paris, Spark au repos)

1. `scripts/spark/spark-activity.sh` : aucun client autre que la session ; sinon reporter et dire quand.
2. La chaine : `bash /tmp/claude-501/s/154440432053/scratchpad/hf-watch/aba-v0350-chain.sh` en
   arriere-plan (caffeinate -dimsu devant, le service revient par le trap du runner a chaque passage ;
   la chaine refuse si le temoin n'est pas vert = garde couleur).
3. Pendant : relire `aba-v0350.progress` et le journal `results/aba-v0350-1209.log` (Paris).
4. Apres : `read-aba.py` ; tableau A/B/B2/A' au proprietaire (une ligne par mesure : sonde prose/code,
   banc s7 1/4/8/16, pool KV, hote, prefixe, portes, rejeu pour B2), le verdict contre le critere
   propose plus bas ; verifier qu'il sert `0ab006d` sur 0.34.0 et 44 OK.

Critere propose (a montrer, une question) : B garde si le banc a 8 ou 1 clients gagne >= 2 % hors
ecart A-A', prefill et sonde non en baisse hors ecart, pool KV >= 98 % de A, portes a leur reference,
0 FAIL verifier ; B2 si le prefixe sert comme B et les sorties cachees = sorties froides.

Fait quand : les tableaux existent, `etat` montre 0ab006d / v0.34.0, verifier 44 OK, lu apres la fin.

### Etape 3 : preparer le terrain Qwen4 (lecture seule, pour le prochain GO)

1. Les trois recettes Qwen4 sur une Spark lues (J-R 60.4/71.5/101.5 c1, inferencetune 100.2 c1,
   GB10Hybrid 86 c1) : les noter dans une section du journal avec leurs protocols ; aucune installation.
2. Lire la condition du Qwen4 trial : une finale vLLM porte Qwen4 (v0.35.0, verifie) ; l'essai demanderait
   un checkpoint nu Qwen/RadixArk, des portes echantillonnees, DFlash2 k=8.
3. Une ligne au proprietaire quand l'etape 2 est finie.

### Etape 4 : journal, commit, pousses

1. Section en tete de `scripts/spark/WATCH-flash-next.md` (fenetre UTC, sources, classification, decision,
   tableau A-B-A), heure par `date -u`.
2. Commit (journal par chemin explicite), puis la question du push harness (autorisee d'avance) et celle
   de la branche recipe (jamist poussee sans GO).

## 4. Outils

| besoin | commande |
|---|---|
| replay | `python3 /private/tmp/claude-501/s/154440432053/scratchpad/hf-watch/replay.py` |
| bases 0.34/0.35 | `/tmp/claude-501/s/154440432053/scratchpad/hf-watch/trees/` |
| overlays 0.34 | `.../served034/` ; diffs `.../diffs/` ; montages `.../mounts.tsv` |
| temoin | `ssh -n -i ~/.ssh/id_rsa kupham@100.100.9.40 'cd ~/essai-v0350 && IMAGE=vllm/vllm-openai:v0.35.0 bash tests/overlay-import.sh'` |
| chaine | `/tmp/claude-501/s/154440432053/scratchpad/hf-watch/aba-v0350-chain.sh` |
| etat / verifier | `SPARK_HOST_FORCE=192.168.1.55 scripts/spark/serve-public-recipe.sh etat` puis `verifier` |

## 5. Questions ouvertes (une a la fois)

1. GO et critere de l'A-B-A (si la chaine n'a pas deja tourne) et sa fenetre.
2. Garder 0.35.0 comme defaut par le chemin E4 (branche vers le main de la recette, serve.sh, tag, push)
   si B est garde : nouveau GO, apres les tableaux.
3. Pousser la branche `v0.35-port` (deja poussee : 7d19146 + cc4ea17 sur origin, la suite se pousse ici).
