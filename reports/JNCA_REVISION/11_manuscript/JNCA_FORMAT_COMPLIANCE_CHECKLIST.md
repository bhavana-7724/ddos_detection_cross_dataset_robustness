# Official Journal of Network and Computer Applications (Elsevier) Compliance Checklist

| Requirement | Verified Standard (JNCA Guide for Authors) | Status in Revision | Artifact |
| --- | --- | --- | --- |
| Document Class | `elsarticle` (`[preprint,12pt]` or `[3p,10pt]` / `[5p]`) using review/preprint format | Compliant (`\documentclass[preprint,12pt]{elsarticle}`) | `11_manuscript/JNCA_Revised_Manuscript.tex` |
| Highlights | 3-5 bullets, max 85 chars incl. spaces each | Verified (5 bullets, all <= 80 chars) | `11_manuscript/HIGHLIGHTS.txt` |
| Graphical Abstract | Separate pictorial image file | Generated in PDF/PNG/SVG | `figures/png/fig00_graphical_abstract.png` |
| Abstract & Keywords | Concise abstract + up to 6 keywords (`\sep`) | Included cleanly in `frontmatter` | `JNCA_Revised_Manuscript.tex` |
| CRediT Author Statement | Individual Contributor Roles Taxonomy entries | Added explicitly before References (preserving verified team names) | `JNCA_Revised_Manuscript.tex` |
| Data & Code Availability | Public dataset citations + GitHub URL + revision scope note | Added explicitly | `JNCA_Revised_Manuscript.tex` |
| Competing Interest & AI Disclosure | Required Elsevier declarations | Preserved transparently without fabrication | `JNCA_Revised_Manuscript.tex` |
| Reference Style | Numbered (`elsarticle-num` / verified DOI links) | Verified `\bibitem` entries with DOIs | `JNCA_Revised_Manuscript.tex` |
| Spelling & Units | Consistent British English (`generalisation`, `harmonisation`), SI/explicit units | Checked across revised manuscript | `JNCA_Revised_Manuscript.tex` |
