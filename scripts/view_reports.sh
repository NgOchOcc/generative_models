#!/bin/bash

# View all evaluation reports
# Usage: ./scripts/view_reports.sh [checkpoint_name]

GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Evaluation Reports${NC}"
echo -e "${BLUE}========================================${NC}\n"

if [ ! -d "evaluations" ]; then
    echo -e "${YELLOW}No evaluations directory${NC}"
    exit 0
fi

REPORT_COUNT=$(find evaluations -type f -name "*.txt" 2>/dev/null | wc -l)

if [ "$REPORT_COUNT" -eq 0 ]; then
    echo -e "${YELLOW}No evaluation reports found${NC}"
    exit 0
fi

echo -e "${GREEN}Total reports: $REPORT_COUNT${NC}\n"

# If specific report requested
if [ ! -z "$1" ]; then
    REPORT="evaluations/report_$1.txt"
    if [ -f "$REPORT" ]; then
        echo -e "${GREEN}Content of $REPORT:${NC}\n"
        cat "$REPORT"
    else
        echo -e "${YELLOW}Report not found: $REPORT${NC}"
        echo -e "${YELLOW}Available reports:${NC}"
        ls -1 evaluations/report_*.txt 2>/dev/null | sed 's/evaluations\/report_/  - /g' | sed 's/.txt//'
    fi
else
    echo -e "${GREEN}Available reports:${NC}\n"
    ls -lh evaluations/report_*.txt 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
    echo ""
    echo -e "${BLUE}To view a report:${NC}"
    echo "  ./scripts/view_reports.sh checkpoint_step_1000"
fi
