# TODO

## 1. Metrics can't distinguish replicator succession from single-replicator takeover

Seed 1 post-transition: the metrics show a smooth takeover (unique_tapes declining, high_order_entropy rising monotonically to 5.3). But visually the video shows one replicator taking over and then being displaced by a second replicator. The current metrics (spatial_structure, unique_tapes, kmer_entropy) can't distinguish succession from continued dominance — they only measure aggregate structure, not identity continuity.

Likely needed: some form of identity tracking across snapshots. The dominant pattern at epoch 6000 vs epoch 7000 — is it the same substring or a different one? `max_kmer_count` tracks the count of the top k-mer but not which k-mer it is. Even just logging the top k-mer's hash or raw bytes at each snapshot would let us detect when the dominant species changes.
