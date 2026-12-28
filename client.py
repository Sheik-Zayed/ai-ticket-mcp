import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def print_menu():
    print("\n" + "=" * 50)
    print("AI Ticket Management System")
    print("=" * 50)
    print("1. Create Ticket")
    print("2. List Tickets")
    print("3. Get Ticket")
    print("4. Add Comment")
    print("5. Search Knowledge Base")
    print("6. Update Ticket Status")
    print("7. Resolve Ticket")
    print("8. Assign Ticket")
    print("9. Ticket Queue Stats")
    print("10. Find Similar Tickets")
    print("11. Auto-Triage Ticket")
    print("12. Promote Ticket to KB")
    print("13. Show Available Tools")
    print("14. Exit")
    print("=" * 50)


def pretty_print(result):
    try:
        print(json.dumps(json.loads(result), indent=2))
    except Exception:
        print(result)


async def main():

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.server.mcp_server"]
    )

    async with stdio_client(server_params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        print("\nConnected to MCP Server Successfully!\n")

        while True:

            print_menu()

            choice = input("Select an option: ").strip()

            try:

                # ------------------------
                # CREATE TICKET
                # ------------------------
                if choice == "1":

                    print("\nCREATE TICKET")

                    title = input("Title: ")
                    description = input("Description: ")
                    priority = input(
                        "Priority (low/medium/high/critical): "
                    )
                    category = input(
                        "Category (bug/feature/question/other): "
                    )
                    created_by = input("Created By: ")

                    result = await session.call_tool(
                        "create_ticket",
                        {
                            "title": title,
                            "description": description,
                            "priority": priority,
                            "category": category,
                            "created_by": created_by
                        }
                    )

                    print("\nTicket Created:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # LIST TICKETS
                # ------------------------
                elif choice == "2":

                    result = await session.call_tool(
                        "list_tickets",
                        {}
                    )

                    print("\nAll Tickets:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # GET TICKET
                # ------------------------
                elif choice == "3":

                    ticket_id = input(
                        "Enter Ticket ID: "
                    )

                    result = await session.call_tool(
                        "get_ticket",
                        {
                            "ticket_id": ticket_id
                        }
                    )

                    print("\nTicket Details:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # ADD COMMENT
                # ------------------------
                elif choice == "4":

                    ticket_id = input(
                        "Ticket ID: "
                    )

                    author = input(
                        "Author: "
                    )

                    content = input(
                        "Comment: "
                    )

                    result = await session.call_tool(
                        "add_comment",
                        {
                            "ticket_id": ticket_id,
                            "author": author,
                            "content": content
                        }
                    )

                    print("\nComment Added:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # SEARCH KB
                # ------------------------
                elif choice == "5":

                    query = input(
                        "Search Query: "
                    )

                    result = await session.call_tool(
                        "search_kb",
                        {
                            "query": query
                        }
                    )

                    print("\nSearch Results:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # UPDATE STATUS
                # ------------------------
                elif choice == "6":

                    ticket_id = input(
                        "Ticket ID: "
                    )

                    print("\nAvailable Status:")
                    print("Open")
                    print("In Progress")
                    print("Resolved")
                    print("Closed")

                    status = input(
                        "\nEnter New Status: "
                    )

                    result = await session.call_tool(
                        "update_ticket_status",
                        {
                            "ticket_id": ticket_id,
                            "status": status
                        }
                    )

                    print("\nStatus Updated:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # RESOLVE TICKET
                # ------------------------
                elif choice == "7":

                    ticket_id = input(
                        "Ticket ID: "
                    )

                    result = await session.call_tool(
                        "resolve_ticket",
                        {
                            "ticket_id": ticket_id
                        }
                    )

                    print("\nTicket Resolved:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # ASSIGN TICKET
                # ------------------------
                elif choice == "8":

                    ticket_id = input("Ticket ID: ")
                    assigned_to = input("Assign To (team or user): ")

                    result = await session.call_tool(
                        "assign_ticket",
                        {
                            "ticket_id": ticket_id,
                            "assigned_to": assigned_to,
                        }
                    )

                    print("\nTicket Assigned:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # TICKET STATS
                # ------------------------
                elif choice == "9":

                    result = await session.call_tool("get_ticket_stats", {})

                    print("\nSupport Queue Statistics:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # FIND SIMILAR TICKETS
                # ------------------------
                elif choice == "10":

                    query = input("Issue summary/keywords: ")
                    result = await session.call_tool(
                        "find_similar_tickets",
                        {"query": query, "open_only": False, "limit": 5},
                    )
                    print("\nSimilar Tickets:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # AUTO-TRIAGE TICKET
                # ------------------------
                elif choice == "11":

                    ticket_id = input("Ticket ID: ")
                    apply_choice = input("Apply recommendations to DB? (y/N): ").strip().lower() == "y"
                    result = await session.call_tool(
                        "auto_triage_ticket",
                        {"ticket_id": ticket_id, "apply": apply_choice},
                    )
                    print("\nAuto-Triage Result:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # PROMOTE TO KB
                # ------------------------
                elif choice == "12":

                    ticket_id = input("Ticket ID to promote: ")
                    result = await session.call_tool(
                        "promote_ticket_to_kb",
                        {"ticket_id": ticket_id},
                    )
                    print("\nPromoted to KB:\n")
                    pretty_print(result.content[0].text)

                # ------------------------
                # SHOW TOOLS
                # ------------------------
                elif choice == "13":

                    tools = await session.list_tools()

                    print("\nAvailable Tools:\n")

                    for tool in tools.tools:
                        print(f"- {tool.name}")
                        print(f"  {tool.description}\n")

                # ------------------------
                # EXIT
                # ------------------------
                elif choice == "14":

                    print("\nGoodbye!")
                    break

                else:

                    print("\nInvalid choice.")

            except Exception as e:

                print(f"\nError: {e}")


if __name__ == "__main__":

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(
            asyncio.WindowsProactorEventLoopPolicy()
        )

    asyncio.run(main())
