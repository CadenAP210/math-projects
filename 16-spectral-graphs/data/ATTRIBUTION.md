# Data sources

`scripts/prepare_data.py` builds `graphs.npz` from these sources. The raw downloads are not committed.

## Zachary's karate club

Wayne W. Zachary, "An information flow model for conflict and fission in small groups", *Journal of
Anthropological Research* 33(4), 452–473, 1977. Loaded from networkx (`networkx.karate_club_graph`), whose `club`
attribute gives the two clubs after the split.

## Email network (email-Eu-core)

From the Stanford Network Analysis Project, <https://snap.stanford.edu/data/email-Eu-core.html>: who emailed whom
at a large European research institution, with each member's department.

Jure Leskovec, Jon Kleinberg and Christos Faloutsos, "Graph evolution: densification and shrinking diameters",
*ACM TKDD* 1(1), 2007. Hao Yin, Austin Benson, Jure Leskovec and David Gleich, "Local higher-order graph
clustering", KDD 2017.

## Political blogs

Lada Adamic and Natalie Glance, "The political blogosphere and the 2004 U.S. election: divided they blog",
LinkKDD 2005. Downloaded as `polblogs.gml` from Mark Newman's network data page,
<https://websites.umich.edu/~mejn/netdata/>.

## Wikipedia (Wikispeedia)

From SNAP, <https://snap.stanford.edu/data/wikispeedia.html>: the links between the 4,604 articles of the 2007
Wikipedia for Schools selection, and each article's subject categories. Article text is from Wikipedia under
CC BY-SA.

Robert West and Jure Leskovec, "Human wayfinding in information networks", WWW 2012. Robert West, Joelle Pineau
and Doina Precup, "Wikispeedia: an online game for inferring semantic distances between concepts", IJCAI 2009.
