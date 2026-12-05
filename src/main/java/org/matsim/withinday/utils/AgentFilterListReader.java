package org.matsim.withinday.utils;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Interprets the value of {@code withinday.agentFilterList}.
 * <ul>
 *   <li><b>csv file</b> (the value ends with {@code .csv} or is an existing file): the columns
 *       {@code agent_id} (also {@code agentid}, {@code person_id}, {@code id}) and {@code role}
 *       (also {@code split}, {@code dataset}, {@code set}) with values starting with {@code train} or {@code test}
 *       give the train and test agents explicitly. Other columns are ignored (header names are case-insensitive).
 *       Without a role column the file is a plain id list.</li>
 *   <li><b>simple list</b> (everything else): comma separated agent ids. The train and test agents are the same list.</li>
 * </ul>
 * Ids keep their order of appearance and are de-duplicated; an id listed as train and as test stays a train agent.
 */
public final class AgentFilterListReader {

    private static final List<String> ID_COLUMNS = Arrays.asList("agent_id", "agentid", "person_id", "id");
    private static final List<String> ROLE_COLUMNS = Arrays.asList("role", "split", "dataset", "set");

    /** Train and test agent ids as written in the input, plus how they were given. */
    public static final class Result {
        public final List<String> train;
        public final List<String> test;
        public final int skippedRows;
        /** {@code true} if the value was a csv file, {@code false} for a simple id list. */
        public final boolean fromFile;
        /** {@code true} if no explicit test agents were given and the train agents are used for testing as well. */
        public final boolean sameForTrainAndTest;

        Result(List<String> train, List<String> test, int skippedRows, boolean fromFile, boolean sameForTrainAndTest) {
            this.train = train;
            this.test = test;
            this.skippedRows = skippedRows;
            this.fromFile = fromFile;
            this.sameForTrainAndTest = sameForTrainAndTest;
        }
    }

    private AgentFilterListReader() {}

    /**
     * @param value the value of {@code withinday.agentFilterList}: a csv file path or comma separated agent ids
     * @return the train and test agent ids
     * @throws IOException if a csv file cannot be read
     * @throws IllegalArgumentException if a csv file is empty or has no agent id column
     */
    public static Result parse(String value) throws IOException {
        if (isFile(value)) return read(Paths.get(value.trim()));

        Set<String> ids = new LinkedHashSet<>();
        for (String part : value.split(",")) {
            if (!part.isBlank()) ids.add(part.trim());
        }
        return new Result(new ArrayList<>(ids), new ArrayList<>(ids), 0, false, true);
    }

    /** A value is a csv file if it ends with {@code .csv} or names an existing file. */
    public static boolean isFile(String value) {
        String v = value.trim();
        if (v.toLowerCase(Locale.ROOT).endsWith(".csv")) return true;
        try {
            return Files.isRegularFile(Paths.get(v));
        } catch (InvalidPathException e) {
            return false;                       // not a path, so it is a list of ids
        }
    }

    /**
     * @param file the csv file
     * @return the train and test agent ids
     * @throws IOException if the file cannot be read
     * @throws IllegalArgumentException if the file is empty or has no agent id column
     */
    public static Result read(Path file) throws IOException {
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        int first = 0;
        while (first < lines.size() && lines.get(first).isBlank()) first++;
        if (first == lines.size()) throw new IllegalArgumentException("file is empty");

        List<String> header = splitCsvLine(stripBom(lines.get(first)));
        int idCol = indexOfAny(header, ID_COLUMNS);
        int roleCol = indexOfAny(header, ROLE_COLUMNS);
        if (idCol < 0) throw new IllegalArgumentException("no agent id column found (expected one of " + ID_COLUMNS + ") in header " + header);

        Set<String> train = new LinkedHashSet<>();
        Set<String> test = new LinkedHashSet<>();
        int skipped = 0;
        for (int i = first + 1; i < lines.size(); i++) {
            if (lines.get(i).isBlank()) continue;
            List<String> cells = splitCsvLine(lines.get(i));
            if (idCol >= cells.size() || cells.get(idCol).isEmpty()) { skipped++; continue; }
            String id = cells.get(idCol);

            if (roleCol < 0) { train.add(id); continue; }
            String role = (roleCol < cells.size() ? cells.get(roleCol) : "").toLowerCase(Locale.ROOT);
            if (role.startsWith("train")) train.add(id);
            else if (role.startsWith("test")) test.add(id);
            else skipped++;
        }

        if (roleCol < 0) {                          // plain id list in a file: train and test agents are the same
            return new Result(new ArrayList<>(train), new ArrayList<>(train), skipped, true, true);
        }
        test.removeAll(train);                      // the two lists must stay disjoint
        return new Result(new ArrayList<>(train), new ArrayList<>(test), skipped, true, false);
    }

    private static int indexOfAny(List<String> header, List<String> names) {
        for (int i = 0; i < header.size(); i++) {
            if (names.contains(header.get(i).toLowerCase(Locale.ROOT))) return i;
        }
        return -1;
    }

    private static String stripBom(String s) {
        return !s.isEmpty() && s.charAt(0) == '﻿' ? s.substring(1) : s;
    }

    /** Splits one csv line; handles double quoted cells with commas and doubled quotes. Cells are trimmed. */
    static List<String> splitCsvLine(String line) {
        List<String> cells = new ArrayList<>();
        StringBuilder cell = new StringBuilder();
        boolean quoted = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (quoted) {
                if (c == '"') {
                    if (i + 1 < line.length() && line.charAt(i + 1) == '"') { cell.append('"'); i++; }
                    else quoted = false;
                } else cell.append(c);
            } else if (c == '"') quoted = true;
            else if (c == ',') { cells.add(cell.toString().trim()); cell.setLength(0); }
            else cell.append(c);
        }
        cells.add(cell.toString().trim());
        return cells;
    }
}