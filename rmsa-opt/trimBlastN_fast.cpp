/*
 * O(N) hash-indexed drop-in replacement for rMSA/src/trimBlastN.cpp.
 * Preserves 100% byte-identical output ordering and reverse-complement semantics.
 */
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

static void split_str(const string &line, vector<string> &line_vec, const char delimiter = '\t') {
    line_vec.clear();
    bool within_word = false;
    for (size_t pos = 0; pos < line.size(); pos++) {
        if (line[pos] == delimiter) {
            within_word = false;
            continue;
        }
        if (!within_word) {
            within_word = true;
            line_vec.emplace_back();
        }
        line_vec.back() += line[pos];
    }
}

static void reverse_complement(const string &watson, string &crick) {
    const size_t Lfrag = watson.size();
    crick.resize(Lfrag);
    for (size_t i = 0; i < Lfrag; i++) {
        char w = watson[Lfrag - 1 - i];
        char C;
        switch (w) {
            case 'A': case 'I': C = 'T'; break;
            case 'C': C = 'G'; break;
            case 'G': C = 'C'; break;
            case 'T': case 'U': C = 'A'; break;
            case 'W': C = 'W'; break;
            case 'S': C = 'S'; break;
            case 'M': C = 'K'; break;
            case 'K': C = 'M'; break;
            case 'R': C = 'Y'; break;
            case 'Y': C = 'R'; break;
            case 'B': C = 'V'; break;
            case 'D': C = 'H'; break;
            case 'H': C = 'D'; break;
            case 'V': C = 'B'; break;
            case 'N': C = 'N'; break;
            case 'Z': C = 'Z'; break;
            case 'a': case 'i': C = 't'; break;
            case 'c': C = 'g'; break;
            case 'g': C = 'c'; break;
            case 't': case 'u': C = 'a'; break;
            case 'w': C = 'w'; break;
            case 's': C = 's'; break;
            case 'm': C = 'k'; break;
            case 'k': C = 'm'; break;
            case 'r': C = 'y'; break;
            case 'y': C = 'r'; break;
            case 'b': C = 'v'; break;
            case 'd': C = 'h'; break;
            case 'h': C = 'd'; break;
            case 'v': C = 'b'; break;
            case 'n': C = 'n'; break;
            case 'z': C = 'z'; break;
            case '*': C = '*'; break;
            case '-': C = '-'; break;
            case '.': C = '.'; break;
            default:  C = 'N'; break;
        }
        crick[i] = C;
    }
}

static void getSeqTxtHash(
    const unordered_map<string, vector<size_t>> &acc_idx,
    const vector<size_t> &from_list,
    const vector<size_t> &to_list,
    const int L,
    const string &header,
    const string &sequence,
    vector<pair<size_t, string>> &seq_pair
) {
    auto it = acc_idx.find(header);
    if (it == acc_idx.end()) return;
    string fragment, rc_buf, rec;
    for (size_t n : it->second) {
        size_t from, to;
        char fr;
        if (from_list[n] < to_list[n]) {
            from = from_list[n];
            to   = to_list[n];
            fr   = 'f';
        } else {
            from = to_list[n];
            to   = from_list[n];
            fr   = 'r';
        }
        if (from < (size_t)L + 1) from = 1;
        else from -= (size_t)L;
        to += (size_t)L;
        fragment = sequence.substr(from - 1, to - from + 1);
        if (fr == 'r') {
            reverse_complement(fragment, rc_buf);
            fragment.swap(rc_buf);
        }
        rec.clear();
        rec.reserve(header.size() + fragment.size() + 40);
        rec.push_back('>');
        rec += header;
        rec.push_back('_');
        rec += to_string(from);
        rec.push_back('_');
        rec += to_string(to);
        rec.push_back('_');
        rec.push_back(fr);
        rec.push_back('\n');
        rec += fragment;
        rec.push_back('\n');
        seq_pair.emplace_back(n, move(rec));
    }
}

int main(int argc, char **argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if (argc < 3) {
        cerr << "Usage: trimBlastN blastnt.db blastnt.tab L [outfile]\n";
        return 0;
    }
    string indbfile = argv[1];
    string intabfile = argv[2];
    int L = (argc <= 3) ? 0 : atoi(argv[3]);
    string outfile = (argc <= 4) ? "-" : argv[4];

    unordered_map<string, vector<size_t>> acc_idx;
    vector<size_t> from_list, to_list;
    acc_idx.reserve(262144);
    from_list.reserve(262144);
    to_list.reserve(262144);

    string line;
    vector<string> line_vec;
    ifstream fp_in;
    if (intabfile != "-") fp_in.open(intabfile, ios::in);
    istream &tab_in = (intabfile != "-") ? (istream &)fp_in : cin;
    while (getline(tab_in, line)) {
        if (line.empty()) continue;
        split_str(line, line_vec, '\t');
        if (line_vec.size() <= 2) {
            cerr << "FATAL ERROR! Less than 3 columns in " << intabfile << "\n";
            return 0;
        }
        size_t idx = from_list.size();
        acc_idx[line_vec[0]].push_back(idx);
        from_list.push_back((size_t)atoi(line_vec[1].c_str()));
        to_list.push_back((size_t)atoi(line_vec[2].c_str()));
    }
    if (fp_in.is_open()) fp_in.close();

    if (indbfile != "-") fp_in.open(indbfile, ios::in);
    istream &db_in = (indbfile != "-") ? (istream &)fp_in : cin;
    string sequence, header;
    vector<pair<size_t, string>> seq_pair;
    while (getline(db_in, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (!sequence.empty()) {
                getSeqTxtHash(acc_idx, from_list, to_list, L, header, sequence, seq_pair);
            }
            sequence.clear();
            split_str(line, line_vec, ' ');
            header = line_vec[0].substr(1);
        } else {
            sequence += line;
        }
    }
    getSeqTxtHash(acc_idx, from_list, to_list, L, header, sequence, seq_pair);
    if (fp_in.is_open()) fp_in.close();

    sort(seq_pair.begin(), seq_pair.end());
    ofstream fp_out;
    if (outfile != "-") fp_out.open(outfile, ofstream::out);
    ostream &out = (outfile != "-") ? (ostream &)fp_out : cout;
    for (const auto &p : seq_pair) out << p.second;
    if (outfile == "-") out.flush();
    return 0;
}
