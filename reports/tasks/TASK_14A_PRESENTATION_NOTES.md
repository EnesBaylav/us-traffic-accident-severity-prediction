# TASK-14A — Presentation Notes (EN/TR)

## Why did we perform Checkpoint Sampling Recovery instead of retraining CTGAN?

**EN:** All four 50-epoch CTGAN generators already completed training cleanly with exact checkpoint replay. Retraining or changing epochs/architecture would alter the predeclared protocol; instead, TASK-14A tests whether bounded additional conditional sampling from the exact frozen checkpoints (seed 43) can recover the Severity 1 shortfall without modifying TASK-14's original PARTIAL record.

**TR:** Dört 50-epoch CTGAN generator zaten hatasız tamamlandı ve exact replay verdi. Yeniden eğitim protokolü değiştirirdi; bunun yerine TASK-14A mevcut frozen checkpoint'lerden seed=43 ile kontrollü ek örnekleme yaparak Severity 1 açığının kapatılıp kapatılamayacağını orijinal TASK-14 PARTIAL kaydını bozmadan test eder.

## Did we overwrite labels, copy real rows, or fall back to SMOTENC?

**EN:** No. Every candidate's actual generated Severity was verified; wrong-class rows and invalid-domain rows were strictly rejected. No real rows were duplicated, no labels were overwritten, and no SMOTENC fallback was used.

**TR:** Hayır. Her adayın ürettiği gerçek Severity doğrulandı; yanlış sınıflı ve geçersiz domainli kayıtlar reddedildi. Gerçek kayıt kopyalama, etiket değiştirme veya SMOTENC fallback kesinlikle kullanılmadı.

## Does completing the recovery budget mean CTGAN has high statistical fidelity?

**EN:** No. Reaching target counts via heavy rejection sampling only satisfies the numerical sample-size contract; it can shift the accepted distribution and does not prove fidelity or classifier utility, which are evaluated separately in TASK-15 and TASK-16.

**TR:** Hayır. Yüksek reddetme oranlı rejection sampling ile hedef sayıya ulaşmak yalnızca sayısal bütçeyi karşılar; kabul edilen dağılımı kaydırabilir ve fidelity/utility kanıtı değildir. Kapsamlı değerlendirme TASK-15 ve TASK-16'da yapılacaktır.
